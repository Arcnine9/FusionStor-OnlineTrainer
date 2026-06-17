# NPU-NVMe 与 FusionStor 适配难点报告

> 报告范围：将 `npu-nvme`（SPDK 直通库）作为迁移后端接入 `FusionStor/OnlineTrainer` 时遇到或预计遇到的系统性难点。
>
> 基于对两个代码库的深度代码审查、实际运行测试、以及 PyTorch NPU / MindSpore / SPDK 运行时行为分析。

---

## 1. 框架生态与运行时环境差异

### 1.1 PyTorch NPU vs MindSpore 的根本差异

| 维度 | FusionStor (PyTorch NPU) | npu-nvme (MindSpore) | 影响 |
|------|-------------------------|---------------------|------|
| 框架 | `torch` + `torch_npu` | `mindspore` (ms) | API 完全不兼容 |
| 设备指针 | `tensor.data_ptr()` | `tensor._data_ptr()` / `data_ptr()` | npu-nvme 的 `direct_checkpoint.py` 中写了多层 MindSpore fallback，无法直接复用 |
| 显存分配 | `torch.empty(..., device='npu')` | `ms.Tensor(...)` | PyTorch 的 `storage().resize_(0)` 机制是 FusionStor 显存释放的核心，MindSpore 无此概念 |
| 流/事件 | `torch.npu.Stream` / `torch.npu.Event` | `aclrtStream` / `aclrtEvent` | npu-nvme C 层使用 ACL 原生事件，PyTorch NPU 对其封装了一层，事件对象不能直接互通 |
| 张量生命周期 | autograd 计算图引用 | MindSpore 静态图 | FusionStor 的 `resize_(0)` 会检查 RuntimeError（避免破坏 autograd），这在 MindSpore 中不存在 |

**结论**：npu-nvme 的 Python 层（`direct_checkpoint.py`、`transfer_api.py`）**无法直接复用**，必须重写一套 PyTorch NPU 适配层（我们已做：`npu_nvme_backend.py`）。

### 1.2 CANN 运行时环境冲突

**现象**：在非交互式 shell 或未 source `setenv.bash` 的环境中，`import torch_npu` 后创建 NPU tensor 直接崩溃：

```
RuntimeError: Initialize: ... AclSetCompileopt(aclCompileOpt::ACL_PRECISION_MODE, ...), error code is 500001
Failed to import Python module [ModuleNotFoundError: No module named 'tbe'].
```

**根因**：
- `torch_npu` 依赖 CANN Toolkit 的完整环境变量（`ASCEND_INSTALL_PATH`、`LD_LIBRARY_PATH`、`PYTHONPATH` 等）。
- 当前用户的家目录安装（conda env `ms_2.5`）与系统级 `/usr/local/Ascend/` 存在路径冲突。
- `torch_npu` 初始化时会尝试加载 TBE（Tensor Boost Engine）编译器，若 `PYTHONPATH` 未指向正确的 `tbe` 包路径，初始化失败。

**影响**：
- 训练脚本必须在 **正确 source 了 CANN setenv.bash 的 shell** 中运行。
- 使用 `sudo -E` 时，如果当前用户环境变量不完整，sudo 后的进程也会崩溃。
- 自动化测试/CI 难以搭建，因为环境变量依赖交互式登录 shell 的 `.bashrc`。

---

## 2. 内存模型与数据指针风险

### 2.1 PyTorch Storage 的复杂性

FusionStor 的 `SwapTensor` 严重依赖 PyTorch 的 `storage()` 语义：

```python
# swapManager.py
self.storage_size = t.storage().size()   # storage 中的元素总数（可能 > tensor.numel()）
cpu_buffer = torch.empty_like(tensor, device='cpu', pin_memory=True)
self.tensor.data.storage().resize_(0)     # 释放显存但不释放对象
self.tensor.data.storage().resize_(self.storage_size)  # 恢复显存
```

**与 npu-nvme 冲突点**：

1. **Slice / View tensor**：
   ```python
   x = torch.randn(1024, device='npu')
   y = x[128:256]  # y 是 x 的 slice
   ```
   - `y.data_ptr()` 指向 `x` 的 storage 中间位置。
   - `y.storage().size() == 1024`，但 `y.numel() == 128`。
   - npu-nvme 的 `write_batch` 按 `tensor.numel() * element_size()` 传输，**只会传 128 个元素**，这是正确的。
   - 但 `read_batch` 回写时，如果目标 tensor 被 `resize_(0)` 后恢复，`resize_` 是按 `storage_size`（1024）恢复的，而不是 `numel`（128）。
   - **风险**：NVMe 上只存了 128 个元素，但恢复时分配了 1024 个元素的 storage，导致数据布局错乱。

2. **非连续 tensor**：
   ```python
   x = torch.randn(4, 4, device='npu')
   y = x.t()  # transpose，非连续
   ```
   - `y.data_ptr()` 仍然有效，但内存是 stride 分布的。
   - npu-nvme 的 `write_batch` 按 `y.nbytes` 的连续长度传输，**会把整个 storage（包括非 contiguous 的间隙）都传过去**。
   - 读回时如果写入另一个 contiguous tensor，数据布局会完全错误。

3. **非对齐指针**：
   - npu-nvme 的 C 层使用 `spdk_vtophys` 将虚拟地址转物理地址。
   - PyTorch NPU 的 `data_ptr()` 返回的是 **设备虚拟地址**（NPU 侧），SPDK 能否正确识别取决于 CANN 驱动是否将 NPU 显存注册为 DMA 可见。
   - 测试中发现 4KB 小 tensor 可以工作，但 **大 tensor（跨页边界）的 DMA 映射稳定性尚未验证**。

### 2.2 `resize_(0)` 与 NVMe 路径的语义鸿沟

FusionStor 的显存释放核心机制：
```python
self.tensor.data.storage().resize_(0)  # 显存变 0，但 Python 对象保留
```

在 NVMe 路径中：
- D2H 不再是 `copy_` 到 CPU，而是 `write_batch` 到 NVMe。
- 释放显存后，tensor 的 `data_ptr()` 会变为 **无效地址**（或 None）。
- H2D 时，需要先 `resize_(self.storage_size)` 恢复 storage，此时 `data_ptr()` 才会重新有效。
- **难点**：`write_batch` 必须在 `resize_(0)` 之前完成，否则传给 SPDK 的是一个无效指针。

当前 FusionStor 的时序：
```
launch_d2h()     -> async copy to CPU
wait_d2h_and_release() -> wait_event + resize_(0)
```

如果替换为 NVMe：
```
launch_d2h()     -> write_batch (同步或异步？)
wait_d2h_and_release() -> 何时能 resize_(0)？
```

npu-nvme 的 `write_batch` 是**同步调用**（C 函数内部会轮询 SPDK CQ 直到完成），这意味着 `launch_d2h` 本身就是阻塞的。这与 FusionStor 的 **异步 prefetch stream** 设计冲突。

---

## 3. 异步语义与流水线冲突

### 3.1 FusionStor 的异步流水线假设

```python
# swapManager.py
with torch.npu.stream(prefetch_stream):
    self.cpu_buffer.copy_(self.tensor.data, non_blocking=True)
    self.d2h_event.record(prefetch_stream)

# 计算流稍后 wait_event
 torch.npu.current_stream().wait_event(self.d2h_event)
```

核心假设：
- D2H 在独立的 `prefetch_stream` 上异步执行。
- `d2h_event` 记录完成时间点。
- 计算流通过 `wait_event` 与传输流同步，实现 **计算-传输重叠**。

### 3.2 npu-nvme 的同步本质

npu-nvme 的 C 层实现（`src/npu_nvme.c`）：
```c
// process_write_pipeline 内部
while (...) {
    spdk_nvme_qpair_process_completions(qpair, 0);  // 轮询 SPDK CQ
    aclrtSynchronizeEvent(events[i]);               // 同步 NPU event
}
```

- `npu_nvme_transfer_write_batch` 内部是 **busy-polling + 同步等待** 的。
- 虽然 C 层维护了一个 pipeline（NPU copy → SPDK write），但从 Python 调用者的视角，函数返回时 **所有 I/O 已完成**。
- 没有提供 "提交即返回、事后查询完成状态" 的异步 API。

### 3.3 冲突表现

| 场景 | FusionStor 期望 | npu-nvme 实际 | 结果 |
|------|----------------|--------------|------|
| launch_d2h | 非阻塞，立即返回 | write_batch 阻塞到 I/O 完成 | 计算流被阻塞，无重叠 |
| event 同步 | torch.npu.Event 跨流同步 | 无 event 对象 | 无法与计算流做细粒度同步 |
| 多 tensor 并行 | 多个 tensor 同时在 prefetch_stream 上排队 | 单线程轮询，串行处理 | 吞吐量下降 |

**缓解方案（未实现）**：
1. 在 Python 层另起一个 **后台线程** 调用 `write_batch`，主线程立即返回。
2. 后台线程完成后，通过 Python `threading.Event` 通知主线程。
3. 但这会引入 GIL 竞争、线程安全（`NPUNVMEBackend` 的 ctx 不是线程安全的）等新问题。

---

## 4. 缺失功能与接口缺口

### 4.1 `read_batch_host` 缺失

**事实**：
```python
hasattr(lib, 'npu_nvme_transfer_read_batch_host')  # False
hasattr(lib, 'npu_nvme_read_batch_host')           # False
```

**影响**：
- 只能做 **CPU → NVMe 单向写**，无法从 NVMe 读回 CPU。
- 如果训练框架需要先把 checkpoint 读到 CPU 再做后处理（如聚合、压缩），当前库不支持。
-  workaround：NVMe → NPU（`read_batch`）→ NPU → CPU（`tensor.cpu()`），多一步拷贝。

### 4.2 无异步/事件驱动 API

npu-nvme 提供的 API：
```c
int npu_nvme_transfer_write_batch(...);  // 同步
int npu_nvme_transfer_read_batch(...);   // 同步
int npu_nvme_transfer_sync_meta_io(...); // 同步
```

无以下能力：
- 无 `submit_batch` / `poll_completion` 分离接口。
- 无 `Event` 或 `Callback` 机制通知 Python 层 I/O 完成。
- 无批量提交（一次提交多个 batch，统一等待）。

### 4.3 无偏移释放/复用机制

当前 `NPUNVMEBackend` 使用 bump allocator：
```python
self._next_offset += align_up(size, 4096)
```

- 只能分配，不能释放。
- 长期训练会耗尽 NVMe 空间。
- npu-nvme 的 `direct_checkpoint.py` 有 Superblock + Metadata Slot 的完整文件系统抽象，但 `transfer_api` 层没有暴露。

---

## 5. 调度系统与离线规划器的不兼容

### 5.1 `prefetch.config` 的假设

`prefetch.config` 格式：
```
Issued Time: 123 Tensor: 456 From: In_gpu, To: In_cpu tag: relu1
```

离线规划器（`OfflineReducer`）假设只有两个位置：
- `In_gpu`：NPU 显存
- `In_cpu`：CPU 内存

**新增 NVMe 位置后**：
- 需要扩展为 `In_gpu` → `In_nvme` → `In_gpu` 的三段式迁移。
- 离线规划器需要重新建模 NVMe 的带宽、延迟、容量约束。
- `HookManager` 的 `event_type` 枚举（`d2h`, `h2d`, `wait_d2h`, `wait_h2d`）需要增加 `d2nvme`, `nvme2d` 等状态。

### 5.2 Hook 时序与 NVMe 延迟

NVMe 的读写延迟（~100μs）远高于 CPU 内存拷贝（~10μs），但带宽可能更高。

离线规划器生成的 `Issued Time` 是基于 CPU swap 的 profiling 数据。如果直接替换为 NVMe：
- 小 tensor（< 4KB）的 NVMe 读写延迟会成为瓶颈。
- 大 tensor 的带宽优势可能被延迟掩盖（如果调度粒度太细）。
- 需要重新预采样（`pre_profiling`）获取 NVMe 路径的时间数据。

---

## 6. 运行时权限与部署难题

### 6.1 SPDK 的 root 依赖

| 资源 | 权限要求 | 说明 |
|------|---------|------|
| `/dev/hugepages/` | 读写 | SPDK/DPDK 大页内存映射 |
| `/dev/uio0` | 读写 | uio_pci_generic 设备节点 |
| `/sys/bus/pci/devices/.../resource0` | 读写 | PCI BAR 空间访问 |
| `spdk_nvme_probe` | root | 内核 uio 驱动绑定需要 root |

**影响**：
- 训练进程通常以普通用户运行，不能直接使用 `NPUNVMEBackend`。
- `sudo -E` 可以保留环境变量，但：
  - 交互式终端需要输密码。
  - 自动化脚本（如 `train.py`）中嵌入 sudo 极不优雅。
- 若配置 sudo 免密，有安全风险。

### 6.2 多进程/多卡场景

npu-nvme 的 C 层有全局 SPDK 环境初始化：
```c
static int spdk_inited = 0;
if (!spdk_inited) {
    spdk_env_init(&env_opts);
    spdk_inited = 1;
}
```

- 多进程（DataParallel/Distributed）时，每个进程都会尝试 `spdk_env_init`。
- 只有第一个进程能成功，后续进程会成为 **secondary process**（需要 `SPDK_SHM_ID`）。
- C 层虽然读取了 `SPDK_SHM_ID` 环境变量，但 Python 层没有封装多进程初始化逻辑。
- 多卡共享同一块 NVMe 的偏移分配、并发写、数据一致性都是未解决的问题。

---

## 7. 性能与稳定性隐患

### 7.1 带宽瓶颈：SPDK 仍需走 CPU

用户提到 "虽然 SPDK 仍然要走 CPU，但速度比较快"，但需要明确：
- SPDK 是 **用户态驱动**，避免了内核 NVMe 栈的系统调用开销。
- 但数据路径仍然是：**NPU 显存 → Host DMA buffer（大页内存）→ NVMe SSD**。
- `aclrtMemcpy`（NPU → Host）这一步是 **必须经过 CPU 侧大页内存** 的，无法完全 bypass Host DRAM。
- 真正的 "zero-copy" 需要 NPU 和 NVMe 都支持 P2P（Peer-to-Peer）DMA，当前硬件/驱动不支持。

### 7.2 Chunking 带来的对齐浪费

npu-nvme 的 `build_chunks` 对每个 chunk 的 NVMe 偏移按 4KB 对齐：
```python
nvme_offset += align_up(take, 4096)
```

- 如果 tensor 被切成很多小 chunk（如每个 1KB），对齐浪费会非常严重。
- 对于 512-byte block size 的 NVMe，4KB 对齐是保守的，但无法修改（SPDK 要求）。

### 7.3 死锁与看门狗

npu-nvme C 层的 `process_write_pipeline` 有看门狗：
```c
// 50ms 无进展则强制 synchronize
// 超过 3s 打印死锁诊断
```

- 在高负载或 NPU 驱动不稳定时，可能触发看门狗。
- 看门狗强制 `aclrtSynchronizeEvent` 会阻塞整个 pipeline。
- 在训练场景中，如果 `write_batch` 阻塞 3 秒以上，训练步的延迟会严重影响 throughput。

---

## 8. 建议与路线图

### 8.1 短期（1-2 周）：独立验证

- [x] 完成 `NPUNVMEBackend` 封装（已实现）。
- [x] 完成 tensor 粒度小测试（已实现）。
- [ ] 在真实训练负载下测试带宽（如连续写 100 个 100MB tensor，测平均带宽）。
- [ ] 验证非连续 tensor、slice tensor 的传输正确性。
- [ ] 解决 `torch_npu` 初始化环境问题（source setenv.bash 的标准化）。

### 8.2 中期（2-4 周）：初步集成

- [ ] 修改 `SwapTensor`，增加 `nvme_offset` 字段和 `use_nvme` 开关。
- [ ] 实现 `NPUNVMEBackend` 的线程安全版本（或单后台线程模式）。
- [ ] 在 `HookManager` 中增加 `d2nvme` / `nvme2d` 事件类型。
- [ ] 修改 `SwapManager.create_swap_tensor`，支持选择 backend（CPU swap 或 NVMe swap）。
- [ ] 实现 NVMe 偏移的 free list（至少支持 batch 级别的分配-释放循环）。

### 8.3 长期（1-2 月）：系统级优化

- [ ] 扩展 `OfflineReducer` 的代价模型，加入 `In_nvme` 节点。
- [ ] 重新生成 `prefetch.config`，针对 NVMe 路径优化调度计划。
- [ ] 探索多进程共享 NVMe 的方案（SPDK secondary process + 共享偏移分配器）。
- [ ] 解决 root 权限问题（方案：独立 root 守护进程 + IPC，或配置 sudo 免密）。

---

## 附录：关键代码引用

### A.1 PyTorch NPU tensor 指针行为
```python
# 测试命令（需在正确 CANN 环境下运行）
import torch
x = torch.randn(4, device='npu')
print(x.data_ptr())          # NPU 设备虚拟地址
print(x.storage().data_ptr()) # 同上的 storage 基地址
print(x.is_contiguous())     # True
y = x.t()
print(y.is_contiguous())     # False — 风险！
```

### A.2 npu-nvme C 层的同步轮询逻辑
```c
// src/npu_nvme.c: process_write_pipeline
while (spdk_completions < num_tasks) {
    spdk_nvme_qpair_process_completions(qpair, 0);
    // busy polling
}
```

### A.3 FusionStor 的 resize_(0) 机制
```python
# swapManager.py
self.tensor.data.storage().resize_(0)  # 显存释放
self.tensor.data.storage().resize_(self.storage_size)  # 显存恢复
```

---

*报告版本: v1.0*
*生成时间: 2026-06-11*
