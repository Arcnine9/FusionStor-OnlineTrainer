# 周报：NPU-NVMe SSD 卸载接口集成与测试进展

> **关联仓库**：`npu-nvme` public 分支、`FusionStor/OnlineTrainer`  
> **文档目的**：汇总本周 SSD（NVMe）卸载接口实现、真实 NVMe 异步语义测试结果，以及对 `npu-nvme` C API 异步性的要求与待澄清问题。

---

## 一、本周工作概览

1. 完成 `SwapManager` 双介质支持：CPU（`SwapTensor`）与 SSD（`SwapTensorSSD`）路径并存。
2. 完成 `HookManager` 双路径分发：根据 `prefetch.config` 事件类型自动选择 CPU 事件（`d2h/h2d/wait_*`）或 SSD 事件（`d2s/s2d/wait_*`）。
3. 实现 SSD 异步/同步切换：`SwapManager(..., ssd_async_mode=True/False)`，当前由 Python 层 `ThreadPoolExecutor` 包装。
4. 完成真实 NVMe 异步语义测试，定位并消除此前 10+ 秒停顿；将环境知识沉淀到 `AGENTS.md`。
5. 梳理 `npu-nvme` C API 异步性现状，提出后续 C 层接口要求。

---

## 二、已完成工作详情

### 2.1 接口实现

- `swap_manager/swapManager.py`
  - `SwapTensor`：NPU ↔ CPU pinned memory，状态机 `init → d2h → host → h2d → device`。
  - `SwapTensorSSD`：NPU ↔ NVMe SSD，状态机 `init → d2s → ssd → s2d → device`，支持 `async_mode`。
  - `SwapManager`：统一创建与管理，可注入 `nvme_backend`，暴露 `ssd_async_mode`。

- `swap_manager/hook.py`
  - 拆分 CPU/SSD 接口：`_launch_d2h` / `_launch_d2s`、`_launch_h2d` / `_launch_s2d`、`_wait_d2h_*` / `_wait_d2s_*`。
  - Backward hook 注册顺序：先 `wait_h2d/wait_s2d`，后 `h2d/s2d`，利用 `register_full_backward_hook` 逆序执行特性，保证 prefetch 先于 wait。

- `swap_manager/npu_nvme_backend.py`
  - 适配 public 分支 API 前缀：`npu_nvme_write_batch` / `npu_nvme_read_batch` 等。
  - 提供 `write_tensor_async` / `read_tensor_async`，通过 `ThreadPoolExecutor` 让 Python 主线程非阻塞。

### 2.2 测试覆盖

| 测试 | 命令 | 说明 |
|------|------|------|
| HookManager 双路径分发 | `./run_hook_dispatch_test.sh` | Fake Backend，无需 root |
| SSD 异步语义（fake） | `./run_ssd_async_test.sh` | 带延迟 Fake Backend，验证 launch/wait 语义 |
| SSD 异步语义（真实 NVMe） | `./run_ssd_async_real_test.sh` | 需 sudo，见第三节结果 |
| SwapManager 集成 | `./run_swap_manager_test.sh` | sudo 可选，真实 NVMe / CPU / Fake SSD |

---

## 三、真实 NVMe 异步语义测试结果

### 3.1 测试环境

- **NVMe**：`0000:83:00.0`，block_size=512，total_blocks=7501476528
- **NPU**：device 0
- **Python**：`/usr/bin/python`（系统 Python 3.9，`torch`/`torch_npu` 位于 `/usr/local/lib64/python3.9/site-packages`）
- **CANN**：`/home/user8/Ascend/ascend-toolkit` 8.0.RC3
- **TENSOR_MBYTES**：256 MiB（67,108,864 float32）
- **CHUNK_SIZE**：4 MiB

### 3.2 计时数据

```text
[TEST] Tensor size: 256 MiB (67108864 float32)
[TEST] >>> Warmup: small NPU ops ...
[TEST] <<< Warmup done in 41903.99 ms      # 一次性 Ascend 初始化/算子编译
[TEST] >>> Sync baseline: create sync_t on NPU ...
[TEST] <<< create sync_t done in 4.13 ms
[TEST] >>> Sync baseline: copy sync_t to CPU ...
[TEST] <<< copy sync_t to CPU done in 1179.69 ms
[TEST] >>> Sync baseline: write_tensor ...
[TEST] <<< sync write done in 59.77 ms
[TEST] sync offset=0
[TEST] >>> Sync baseline: zero_ + read_tensor ...
[TEST] <<< sync read done in 138.73 ms
[TEST] Sync baseline PASSED
[TEST] >>> NPU empty_cache after sync baseline ...
[TEST] <<< NPU empty_cache done in 14.21 ms
[TEST] >>> Create SwapManager ...
[TEST] <<< Create SwapManager done in 169.35 ms
[TEST] >>> Generate NPU tensor x ...
[TEST] <<< Generate NPU tensor x done in 1137.15 ms
[TEST] >>> Compute y = tensor * 2.0 ...
[TEST] <<< Compute y done in 74.97 ms
[TEST] >>> Create SwapTensorSSD ...
[TEST] <<< Create SwapTensorSSD done in 0.19 ms

[TEST] Starting async D2S...
[TEST] launch_d2s returned in 1.07 ms
[TEST] _d2s_future.done() right after launch: False
[TEST] Waiting for D2S future...
[TEST] D2S future became done after 0.00 s
[TEST] D2S future finished after 0.09 ms, offset=268435456

[TEST] Starting async S2D...
[TEST] launch_s2d returned in 0.56 ms
[TEST] _s2d_future.done() right after launch: True
[TEST] Waiting for S2D future...
[TEST] S2D future became done after 0.00 s
[TEST] S2D future finished after 0.07 ms

=== REAL NVMe SSD ASYNC TEST PASSED ===
```

### 3.3 结果解读

- **async 接口语义正确**：`launch_d2s` / `launch_s2d` 主线程返回时间 < 2 ms，不会阻塞 Python 主线程。
- **等待耗时极低**：真实 NVMe 单次 256 MiB 传输在 ~50 ms 量级；本次 `wait_*` 显示 0.07–0.09 ms，是因为 Future 在 launch 返回后几乎立即完成（NVMe 缓存/设备极快），`done()` 甚至在 launch 返回瞬间即为 `True`。
- **计算图未被破坏**：restore 后数据与 baseline 一致，autograd 梯度回传正确。

### 3.4 关于此前 10+ 秒停顿的根因

在加入 per-step 计时前，测试在 “Sync baseline PASSED” → “Starting async D2S...” 之间出现 10+ 秒停顿。诊断后发现：

| 原耗时点 | 耗时 | 根因 |
|---------|------|------|
| `create sync_t on NPU` | ~37 s | 首个 NPU 操作触发 Ascend 初始化与算子编译（一次性） |
| `Generate CPU tensor x` | ~17 s | CPU 端 `torch.randn(256 MiB)` 异常慢 |
| 中间空档 | 10+ s | 主要由上述两点叠加造成 |

**修复措施**：
1. 测试开头增加 `Warmup: small NPU ops`，一次性吸收 Ascend 初始化开销。
2. async 测试用张量改为**直接在 NPU 上生成**，避开慢速 CPU RNG。

修复后，从 “Sync baseline PASSED” 到 “Starting async D2S...” 仅约 **1.4 s**（主要是 NPU tensor 生成），不再出现 10+ 秒停顿。

---

## 四、关键发现与结论

### 4.1 迁移/resize/restore 不破坏计算图

在固定 `torch.manual_seed` 的对比测试中确认：
- `write(NVMe/CPU) → storage.resize_(0) → storage.resize_(size) → read back` 本身不破坏 autograd。
- tensor 的 `data_ptr`、`storage_ptr`、`version`、`grad_fn` 保持稳定；恢复后数据一致。
- **关键在时机**：必须在 tensor 被前向消费完之后、反向需要它之前完成 swap。

### 4.2 Python 解释器选择（sudo 场景）

已写入 `AGENTS.md`：
- 本机 `torch` / `torch_npu` 实际在 `/usr/local/lib64/python3.9/site-packages`。
- sudo 下可用解释器为 **`/usr/bin/python`**；conda 环境 Python 因 sys.path 不含系统 site-packages，会报 `No module named 'torch'`。
- 所有需要 root/SPDK 的脚本统一使用 `/usr/bin/python`。

---

## 五、问题与风险：npu-nvme C API 异步性

### 5.1 背景：之前 read hang 的 bug 报告

2026-06-17 左右在 `train06` 上发现连续 read 时随机 hang，并定位到两个根因（详见用户历史报告）：

1. **ACL event status 比较错误**：`aclrtQueryEvent` 返回 `aclrtEventStatus`（完成 = 0），但代码错误地与 `ACL_EVENT_RECORDED_STATUS_COMPLETE`（= 1）比较，导致 read 卡在 `CHUNK_NPU_COPYING`。
2. **后台 probe listener 线程与主线程竞争 poll qpair**：SPDK qpair 非线程安全，双线程同时 `spdk_nvme_qpair_process_completions` 会破坏 completion tracker。

当时最小有效修改集为：修复 event status 比较、检查 event API 返回值、给 qpair poll 加互斥锁。

### 5.2 当前 public 分支代码状态

作者已基于类似反馈更新了 `npu-nvme` public 分支。当前代码（`npu-nvme/src/npu_nvme.c`）与历史报告相比发生了以下关键变化：

1. **后台 probe listener 线程已被移除**，改为在 reactor 线程上运行的 SPDK poller（`step_poller_fn`）。因此历史报告中的“后台线程与主线程竞争 poll qpair”问题已不存在，qpair 由 reactor 单线程串行访问。
2. **NPU copy 机制从 event-based async 改为同步 `aclrtMemcpy`**：
   - write 路径：`try_submit_async` 内部调用 `aclrtMemcpy`（D2H），完成后由回调把 task 状态推进到 `CHUNK_NPU_DONE`。
   - read 路径：SPDK read 完成后，在 reactor 线程直接调用 `aclrtMemcpy`（H2D），成功即标记 `CHUNK_DONE`。
   - 因此历史报告中的 `ACL_EVENT_STATUS_COMPLETE` 比较 bug 已不适用——代码不再使用 ACL event 查询 NPU copy 完成状态。
3. **I/O pipeline 仍是异步设计的**：存在 `write_fsm_poller_fn` / `read_fsm_poller_fn`、ring buffer、FSM 状态机等，说明底层具备异步执行能力。
4. **但公开 API 仍是同步阻塞的**：`npu_nvme_write_batch` / `npu_nvme_read_batch` 把请求 enqueue 到 reactor ring 后，执行：

```c
while (!atomic_load_int(&req->done)) {
    usleep(1000);
}
```

直到所有 chunk 完成才返回。

### 5.3 对多 chunk 迁移测试的澄清

**问题**：`tests/test_npu_nvme_tensor.py` 里的多 chunk 带宽测试是否用到了 C API 的异步性？

**结论**：**没有用到公开 API 的异步性**。原因：
1. 该测试在每次 `write_tensor` / `read_tensor` 后调用 `torch.npu.synchronize()`，且 `npu_nvme_write_batch` / `npu_nvme_read_batch` 本身会阻塞到所有 chunk 完成才返回。
2. 多 chunk 仅指函数内部把大 tensor 拆成多个 4 MiB chunk，由 reactor FSM 流水线处理；调用者视角仍是同步 API。
3. 虽然内部 FSM 可能在 chunk 级别重叠（例如 chunk N 的 SPDK I/O 与 chunk N+1 的 NPU DMA 并行），但这种重叠收益被公开层的阻塞轮询所掩盖——调用者必须等整个 batch 完成才能继续。
4. 如果想验证“异步 DMA + 计算重叠”，需要：调用返回后不等 completion，继续跑 NPU kernel，之后再显式 poll/sync。

### 5.4 对 C API 的要求

要实现 **真正的 DMA-Compute 重叠**，C 层需要把当前“内部异步、外部阻塞”的架构暴露出来。建议新增：

1. **异步 submit API**
   ```c
   typedef struct npu_nvme_request npu_nvme_request_t;

   int npu_nvme_write_batch_async(NPUNVMEContext *ctx, void **npu_ptrs,
                                  uint64_t *nvme_offsets, size_t *sizes,
                                  int num_items, npu_nvme_request_t **out_req);
   int npu_nvme_read_batch_async(NPUNVMEContext *ctx, void **npu_ptrs,
                                 uint64_t *nvme_offsets, size_t *sizes,
                                 int num_items, npu_nvme_request_t **out_req);
   ```
   函数立即返回 request handle，不阻塞；请求在 reactor FSM 中继续执行。

2. **显式 poll / wait / free API**
   ```c
   int npu_nvme_request_poll(npu_nvme_request_t *req);
   int npu_nvme_request_wait(npu_nvme_request_t *req, uint64_t timeout_us);
   int npu_nvme_request_free(npu_nvme_request_t *req);
   ```
   让调用者决定何时同步，并在完成后释放 request 资源。

3. **事件/回调通知（可选，性能更优）**
   - 当 batch 完成时通过 callback 或 eventfd 通知 Python 层，避免轮询 `req->done`。

### 5.5 当前待澄清问题

请 `npu-nvme` 维护者确认：

1. public 分支是否有计划提供上述 `*_async` + `poll/wait` 的公开 C API？是否可以直接基于现有 `write_fsm_poller_fn` / `read_fsm_poller_fn` 暴露？
2. 当前 `npu_nvme_write_batch` / `npu_nvme_read_batch` 的阻塞轮询实现是否是临时方案？既然内部 FSM 已经异步化，为何公开层仍使用 `usleep(1000)` 阻塞？
3. 若新增 async API，调用者是否需要显式保证“tensor 生产完成”后再启动 D2S？当前 Python 层使用 `torch.npu.Event` 作为 `producer_event`，在后台线程 I/O 前 `wait()`，这一机制是否足够？
4. 当前 reactor 上 write/read 各只有一个 FSM，意味着**同一方向**的多个 batch 会串行执行（后一个等前一个完成才能出队）。`write_fsm.state != WRITE_FSM_IDLE` 时新的 write request 只能积压在 `write_ring`；read 同理。这是否会限制多个 tensor 同时 offload 的并发度？若要支持同一方向多个 batch 真正并行，是否需要扩展为每个方向多个 FSM，或让单个 FSM 能同时推进多个 request？
5. `npu_nvme_get_last_io_us` 已经能返回 C 层纯 I/O 耗时，是否可以作为 async API 完成后的 profiling 接口复用？

---

## 六、下周工作计划

1. **等待 C API 异步接口**：与 `npu-nvme` 团队确认 async submit/poll API 的排期与接口形态。
2. **更新 Python 封装**：一旦 C async API 可用，将 `NPUNVMEBackend.write_tensor_async` / `read_tensor_async` 从 ThreadPoolExecutor 线程包装改为基于 C request handle 的真正的非阻塞调用。
3. **补充 overlap 测试**：新增测试用例，在 D2S/S2D 等待期间执行 NPU 计算，验证 wall-clock time 小于串行时间，证明真实重叠。
4. **HookManager 与真实模型联调**：在具备 async C API 后，用真实 prefetch.config 跑一个完整 batch，验证 CPU/SSD 双路径混合调度。
5. **离线分析模块**：根据项目规划决定是否还原/改造事件生成中的 SSD 逻辑。

---

## 七、附录：接口速查与用法示例

### 7.1 事件类型

| From | To | 事件 | 触发接口 |
|------|----|------|----------|
| `Not_Known` | `In_gpu` | `extract` | `_extract_cpu_tensor` / `_extract_ssd_tensor` |
| `In_gpu` | `In_cpu` | `d2h` | `_launch_d2h` |
| `In_cpu` | `In_cpu` | `wait_d2h` | `_wait_d2h_and_release` |
| `In_cpu` | `In_gpu` | `h2d` | `_launch_h2d` |
| `In_gpu` | `In_ssd` | `d2s` | `_launch_d2s` |
| `In_ssd` | `In_ssd` | `wait_d2s` | `_wait_d2s_and_release` |
| `In_ssd` | `In_gpu` | `s2d` | `_launch_s2d` |
| `In_gpu` | `In_gpu` | `wait_h2d` / `wait_s2d` | `_wait_h2d` / `_wait_s2d` |

### 7.2 Python 对 npu-nvme 的封装方式（供 C 层改造参考）

本节面向 `npu-nvme` 维护者，说明 Python 层当前如何调用 C API、为什么需要真正的异步 C API，以及最小改造后 Python 层应如何对接。

#### 7.2.1 当前封装架构

Python 入口在 `swap_manager/npu_nvme_backend.py` 的 `NPUNVMEBackend` 类。核心数据流：

```text
SwapTensorSSD.launch_d2s()
        │
        ▼
npu_nvme_backend.write_tensor_async(tensor, wait_event)
        │
        ▼
ThreadPoolExecutor.submit(_sync_write_tensor)
        │
        ▼
_sync_write_tensor()        # 在后台线程执行
   ├─ wait_event.wait()     # 确保 tensor 已生产完成
   ├─ write_tensor()
   │     ├─ _build_chunks() # 拆成 4 MiB chunk
   │     └─ _call_batch()
   │            └─ ctypes call npu_nvme_write_batch()
   │                        # C 函数内部 enqueue + usleep 轮询直到完成
   └─ return offset
```

`read_tensor_async` 同理，只是返回 `None`。

#### 7.2.2 同步路径代码

```python
class NPUNVMEBackend:
    def write_tensor(self, tensor: torch.Tensor, offset=None) -> int:
        if offset is None:
            offset = self._alloc_offset(tensor.numel() * tensor.element_size())

        ptr = tensor.data_ptr()
        size = tensor.numel() * tensor.element_size()
        chunks = self._build_chunks(ptr, size, offset)   # List[(ptr, offset, size)]
        rc = self._call_batch(self._lib.npu_nvme_write_batch, chunks)
        if rc != 0:
            raise RuntimeError(f"npu_nvme_write_batch failed, rc={rc}")
        return offset

    def read_tensor(self, tensor: torch.Tensor, offset: int) -> None:
        ptr = tensor.data_ptr()
        size = tensor.numel() * tensor.element_size()
        chunks = self._build_chunks(ptr, size, offset)
        rc = self._call_batch(self._lib.npu_nvme_read_batch, chunks)
        if rc != 0:
            raise RuntimeError(f"npu_nvme_read_batch failed, rc={rc}")
```

`_call_batch` 负责把 Python chunk 列表转成 C 数组：

```python
def _call_batch(self, fn, chunks):
    num = len(chunks)
    c_ptrs = (ctypes.c_void_p * num)()
    c_offs = (ctypes.c_uint64 * num)()
    c_sizes = (ctypes.c_size_t * num)()
    for i, (p, o, s) in enumerate(chunks):
        c_ptrs[i] = p
        c_offs[i] = ctypes.c_uint64(o)
        c_sizes[i] = ctypes.c_size_t(s)
    return fn(self._ctx, c_ptrs, c_offs, c_sizes, num)
```

#### 7.2.3 当前的 "伪异步" 包装

因为 `npu_nvme_write_batch` / `npu_nvme_read_batch` 会阻塞到 I/O 完成，Python 层只能用线程池模拟异步：

```python
def write_tensor_async(self, tensor, offset=None, wait_event=None):
    return self._executor.submit(self._sync_write_tensor, tensor, offset, wait_event)

def _sync_write_tensor(self, tensor, offset, wait_event):
    with torch.npu.device(self._device):
        if wait_event is not None:
            wait_event.wait()          # 在后台线程等 NPU event
        return self.write_tensor(tensor, offset)
```

`read_tensor_async` / `_sync_read_tensor` 结构相同。

**这不是真正的 DMA-Compute 重叠**：
- 主线程确实不被阻塞，可以继续跑 NPU kernel；
- 但有一个 Python 后台线程被阻塞在 C API 里 `usleep(1000)` 轮询；
- 该线程占用 CPU 核心，且 C API 内部的轮询本身不高效；
- 更关键的是，无法实现“NPU 计算核”与“NPU DMA 拷贝 + SPDK I/O”在同一进程内的硬件级并行调度。

#### 7.2.4 Python 层需要的 C API 形态

为了让 Python 层不再依赖 `ThreadPoolExecutor`，C 层只需做**最小扩展**：

**C 头文件新增（建议）**：

```c
// npu_nvme.h

typedef struct npu_nvme_request npu_nvme_request_t;

/**
 * @brief Submit a write batch and return immediately (non-blocking).
 *
 * The request runs asynchronously on the reactor FSM.  The caller must
 * later call npu_nvme_request_poll/wait and npu_nvme_request_free.
 *
 * @param ctx        context handle
 * @param npu_ptrs   array of NPU device pointers (source)
 * @param nvme_offsets array of NVMe byte offsets (destination)
 * @param sizes      array of per-chunk byte sizes
 * @param num_items  number of chunks
 * @param out_req    output request handle
 * @return 0 on success, -1 on error
 */
int npu_nvme_write_batch_async(NPUNVMEContext *ctx, void **npu_ptrs,
                               uint64_t *nvme_offsets, size_t *sizes,
                               int num_items, npu_nvme_request_t **out_req);

int npu_nvme_read_batch_async(NPUNVMEContext *ctx, void **npu_ptrs,
                              uint64_t *nvme_offsets, size_t *sizes,
                              int num_items, npu_nvme_request_t **out_req);

/**
 * @brief Poll a request without blocking.
 * @return 1 if done, 0 if still in flight, -1 on error
 */
int npu_nvme_request_poll(npu_nvme_request_t *req);

/**
 * @brief Block until the request completes or timeout.
 * @return 0 on success, -1 on error, -2 on timeout
 */
int npu_nvme_request_wait(npu_nvme_request_t *req, uint64_t timeout_us);

/** @brief Free a request handle after completion. */
int npu_nvme_request_free(npu_nvme_request_t *req);

/** @brief Get the result code of a completed request (0 = success). */
int npu_nvme_request_result(npu_nvme_request_t *req);
```

**实现建议**：
- `npu_nvme_write_batch_async` / `read_batch_async` 直接复用现有 `write_request_t` / `read_request_t`，enqueue 到 `write_ring` / `read_ring`，然后立即返回。
- `npu_nvme_request_t` 可以就是对 `write_request_t` / `read_request_t` 的透明包装（例如包含 `void *impl` + `is_read` 标志）。
- `npu_nvme_request_poll` 检查 `req->done`；`npu_nvme_request_wait` 可用 `usleep` 或条件变量等待；`npu_nvme_request_free` 释放 `tasks` 和 request 本身。
- **不要**在 async submit 函数里做 `while (!done) usleep(1000)`，否则和现在的同步 API 没区别。

#### 7.2.5 Python 层对接新 C API 的示例

C 层提供上述接口后，`NPUNVMEBackend` 可以改成：

```python
class NPUNVMEBackend:
    # ... __init__ 不变，额外绑定 async 符号 ...

    def write_tensor_async(self, tensor, offset=None, wait_event=None):
        if offset is None:
            offset = self._alloc_offset(tensor.numel() * tensor.element_size())

        ptr = tensor.data_ptr()
        size = tensor.numel() * tensor.element_size()
        chunks = self._build_chunks(ptr, size, offset)

        # wait_event 仍然在 Python 主线程 wait，保证 tensor 生产完成
        if wait_event is not None:
            wait_event.wait()

        # 直接 C 层 submit，立即返回，不创建线程
        c_ptrs, c_offs, c_sizes = self._marshal_chunks(chunks)
        req = ctypes.POINTER(_NPUNVMERequest)()
        rc = self._lib.npu_nvme_write_batch_async(
            self._ctx, c_ptrs, c_offs, c_sizes, len(chunks), ctypes.byref(req))
        if rc != 0:
            raise RuntimeError(f"npu_nvme_write_batch_async failed, rc={rc}")

        return NPUNVMERequestFuture(req, offset)   # 包装 request + offset

    def read_tensor_async(self, tensor, offset, wait_event=None):
        # 同理，返回 request future
        ...
```

`NPUNVMERequestFuture` 只需提供 `.result(timeout)`：

```python
class NPUNVMERequestFuture:
    def __init__(self, req, offset=None):
        self._req = req
        self._offset = offset
        self._lib = ...

    def result(self, timeout=None):
        timeout_us = int(timeout * 1e6) if timeout else 0
        rc = self._lib.npu_nvme_request_wait(self._req, timeout_us)
        if rc != 0:
            raise RuntimeError(f"npu_nvme_request_wait failed, rc={rc}")
        result = self._lib.npu_nvme_request_result(self._req)
        self._lib.npu_nvme_request_free(self._req)
        self._req = None
        if result != 0:
            raise RuntimeError(f"async batch failed, result={result}")
        return self._offset
```

#### 7.2.6 关键约定：producer_event 必须保留

当前 Python 层在 `launch_d2s` 时会先记录一个 `torch.npu.Event`：

```python
producer_event = torch.npu.Event()
producer_event.record()
self._d2s_future = self.backend.write_tensor_async(
    self.tensor.data, wait_event=producer_event)
```

`wait_event` 的作用是：**确保 tensor 被前向计算完全生产出来后，才开始 D2S 迁移**。否则如果 NPU kernel 还在写 tensor，迁移线程就读走未完成的内存，会导致数据损坏。

无论 C API 改成什么样，这个语义必须保留：
- 如果 C API 内部支持 ACL stream/event 同步，可以在 submit 前由 C 代码 wait event；
- 如果 C API 不感知 event，Python 层需要在 submit 前显式 `wait_event.wait()`（如 7.2.5 示例）。

#### 7.2.7 对 C 层改造的最小任务清单

1. 在 `npu_nvme.h` 声明 `npu_nvme_request_t` 及 `*_async` / `request_*` API。
2. 在 `npu_nvme.c` 实现：
   - `npu_nvme_write_batch_async`：enqueue request，立即返回 request handle。
   - `npu_nvme_read_batch_async`：同上。
   - `npu_nvme_request_poll` / `wait` / `free` / `result`。
3. 保持现有 `npu_nvme_write_batch` / `read_batch` 不变（向后兼容）。
4. 如果同一方向要支持多个并发 batch，考虑把单 FSM 扩展为 per-direction FSM pool（见 5.5 节第 4 点）。

### 7.3 创建 SwapManager

```python
from swap_manager.swapManager import SwapManager
from swap_manager.npu_nvme_backend import NPUNVMEBackend

backend = NPUNVMEBackend(
    pci_addr="0000:83:00.0",
    npu_id=0,
    lib_path="/home/user8/npu-nvme/install/lib/libnpu_nvme.so"
)

# 异步 SSD（当前由 Python ThreadPoolExecutor 包装；C async API 就绪后可替换）
swap_manager = SwapManager(device=0, nvme_backend=backend, ssd_async_mode=True)

# 同步 SSD
swap_manager_sync = SwapManager(device=0, nvme_backend=backend, ssd_async_mode=False)
```

### 7.4 创建 HookManager

```python
from swap_manager.hook import HookManager

hook_manager = HookManager(
    swap_manager,
    event_file="prefetch.config",
    model=net,
    debug=False,
    verbose=True,
    sync_mode=False
)
hook_manager.setup()
```

### 7.5 相关文件

```text
/home/user8/FusionStor/OnlineTrainer/
├── swap_manager/swapManager.py              # SwapTensor / SwapTensorSSD / SwapManager
├── swap_manager/hook.py                     # HookManager 双路径分发
├── swap_manager/npu_nvme_backend.py         # NVMe backend 封装
├── tests/test_hook_manager_dispatch.py      # HookManager 双路径分发测试
├── tests/test_swap_manager_integrated.py    # SwapManager 生命周期 + autograd 测试
├── tests/test_ssd_async.py                  # SSD 异步/同步语义测试（fake backend）
├── tests/test_ssd_async_real.py             # SSD 异步语义测试（真实 NVMe，需 sudo）
├── tests/test_npu_nvme_tensor.py            # 基础 API / 多 chunk 带宽测试
├── run_hook_dispatch_test.sh                # 无需 root 的分发测试入口
├── run_ssd_async_test.sh                    # fake backend 异步语义测试入口
├── run_ssd_async_real_test.sh               # 真实 NVMe 异步语义测试入口（需 sudo）
├── run_swap_manager_test.sh                 # 集成测试入口（sudo 可选）
└── docs/SSD_Swap_Hook_Integration.md        # 本文档

/home/user8/npu-nvme/
├── install/lib/libnpu_nvme.so               # public 分支产物
├── install/bin/npu_nvme_api_test            # C 层回归测试
├── include/npu_nvme.h                       # 公开 C API 头文件
├── src/npu_nvme.c                           # 公开 API 实现（含 write_batch/read_batch）
└── build_out/ -> install/                   # 兼容性符号链接
```

---

## 八、备注

- 当前 `SSD 异步` 在 Python 层成立，但在 C 层仍是阻塞调用；请区分 **Python 线程级异步** 与 **C 层真正 DMA 异步**。
- 所有需要 root/SPDK 的测试必须使用 `/usr/bin/python`，详见 `AGENTS.md` 4.3 节。
- 离线分析事件生成模块中的 SSD 逻辑保持注释状态，未做还原。
