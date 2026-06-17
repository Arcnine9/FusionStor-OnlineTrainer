# Bug Report: npu-nvme `read_batch` 连续调用死锁

## 1. 摘要

在 `libnpu_nvme.so` 的 `npu_nvme_read_batch` / `npu_nvme_transfer_read_batch` 接口中，
**同一个 `NPUNVMEContext` 上连续两次调用 read 会死锁**，并伴随 SPDK 报错：

```
nvme_pcie_common.c: 967:nvme_pcie_qpair_process_completions:
*ERROR*: [0000:83:00.0,...] cpl does not map to outstanding cmd
```

第一次 read 正常返回；第二次 read 进入 `process_read_pipeline` 后无法退出，
CPU 占满一个核，30 秒以上不返回。

## 2. 环境信息

- 机器: train06 (aarch64)
- NVMe: Huawei ES3000 V6 @ 0000:83:00.0
- 驱动: uio_pci_generic (SPDK 用户态)
- npu-nvme: `/home/user8/npu-nvme/build_out/lib/libnpu_nvme.so`
- CANN: 8.0.RC3 (user 目录安装)
- torch: 2.1.0, torch_npu: 2.1.0.post8
- Python: /usr/bin/python 3.9

## 3. 复现方法

### 3.1 最小 Python 复现

文件: `/home/user8/FusionStor/OnlineTrainer/tests/test_read_repro.py`

核心逻辑:

```python
backend = NPUNVMEBackend("0000:83:00.0", 0, chunk_size=4*1024*1024)

shape = (1024 * 1024,)  # 4 MiB
src_a = torch.randn(shape, dtype=torch.float32, device="npu")
src_b = torch.randn(shape, dtype=torch.float32, device="npu")

off_a = backend.write_tensor(src_a)
off_b = backend.write_tensor(src_b)

# 第一次 read: 成功
dst_a = torch.empty(shape, dtype=torch.float32, device="npu")
backend.read_tensor(dst_a, off_a)
assert torch.allclose(dst_a.cpu(), src_a.cpu())

# 第二次 read: 死锁
dst_b = torch.empty(shape, dtype=torch.float32, device="npu")
backend.read_tensor(dst_b, off_b)   # <-- hang here
```

### 3.2 运行命令

```bash
cd /home/user8/FusionStor/OnlineTrainer
sudo pkill -9 -f test_read_repro
sudo rm -f /var/tmp/spdk_pci_lock_0000:83:00.0
./run_repro.sh
```

`run_repro.sh` 内容:

```bash
sudo bash -c "
    source /home/user8/Ascend/ascend-toolkit/set_env.sh
    export PYTHONPATH=/home/user8/.local/lib/python3.9/site-packages:\$PYTHONPATH
    /usr/bin/python tests/test_read_repro.py
"
```

### 3.3 实际输出

```
[OK] A offset=0
[OK] B offset=4194304

[EXP-1] read A then B, plain
[OK] A verified
[ERROR] cpl does not map to outstanding cmd
[ERROR] cpl does not map to outstanding cmd
     ... read B running, elapsed 2.0s
     ... read B running, elapsed 4.0s
     ...
     ... read B running, elapsed 30.0s
[FAIL] read B timed out after 30s
```

## 4. 排除性实验

| 实验 | 结果 | 说明 |
|------|------|------|
| 单次 4KB read | 通过 | Test 2: NPU -> NVMe -> NPU 往返成功 |
| 单次 4MB read | 通过 | Test 3 (单 chunk) 成功 |
| 单次 16MB / 4 chunks read | 通过 | Test 3 (多 chunk) 成功，带宽 ~1GB/s |
| 连续两次 4MB read | **死锁** | read A 通过，read B 死锁 |
| 多个小 tensor 连续 read | **死锁** | 第一次 read 通过，第二次及以后死锁 |

**结论**: 问题与 tensor 大小、chunk 数量无关；与"**连续 read**"强相关。

## 5. 根因分析

### 5.1 代码位置

`src/npu_nvme.c`:
- `npu_nvme_read_batch()` 调用 `process_read_pipeline()`
- `process_read_pipeline()` 主循环:

```c
while (completed_tasks < num_tasks) {
    // 1. submit SPDK read commands
    // 2. drive NPU memcpy (DRAM -> NPU)
    // 3. poll SPDK completions
    int cpl = spdk_nvme_qpair_process_completions(ctx->qpair, 0);
    if (cpl > 0) made_progress = true;
    if (!made_progress) usleep(1);
}
```

### 5.2 问题

退出条件 `completed_tasks == num_tasks` 只保证**当前 batch 的所有 task 在 NPU 侧完成**，
但不保证 qpair 的 completion queue 被彻底 drain。

具体时序:

1. 最后一个 SPDK completion 到达，callback 设置 `task->state = CHUNK_SPDK_DONE`。
2. 主循环发起 `aclrtMemcpyAsync` + `aclrtRecordEvent`。
3. NPU event 完成，主循环将 task 标记为 `CHUNK_DONE`，`completed_tasks++`。
4. 循环退出，函数返回。

但在第 3 步到第 4 步之间，qpair 上可能又出现了一个新的/stale completion
（例如同一 qpair 上之前被延迟处理的 completion，或者 SPDK 内部重排的 completion）。
这个 completion 没有被处理。

当下一次 `read_batch` 提交新的 command 时：
- qpair 的 outstanding cmd 列表是新的 batch 的 command；
- 但 completion queue 里残留的是上一次 batch 的 completion；
- 两者 ID 不匹配 → SPDK 打印 `cpl does not map to outstanding cmd`；
- `process_read_pipeline` 轮询不到匹配当前 batch 的 completion，`completed_tasks` 不再增加 → 死循环。

## 6. 修改方案

### 6.1 推荐方案: pipeline 退出前 drain qpair

在 `process_read_pipeline()` 主循环退出后，增加一个收尾 drain 循环，
把 qpair 上剩余的 completion 全部处理掉：

```c
void process_read_pipeline(NPUNVMEContext *ctx, io_task_t *tasks, int num_tasks) {
    // ... existing pipeline loop ...

    while (completed_tasks < num_tasks) {
        // ... existing logic ...
    }

    /* ---- 新增: 彻底 drain qpair completion queue ---- */
    int drain;
    do {
        drain = spdk_nvme_qpair_process_completions(ctx->qpair, 0);
    } while (drain > 0);
}
```

同样建议在 `process_write_pipeline()` 末尾也加上相同的 drain 逻辑，
避免 write 后残留 completion 影响后续 read/write。

### 6.2 备选方案: 每次调用前 reset qpair 状态

在 `npu_nvme_read_batch` / `npu_nvme_write_batch` 入口处调用：

```c
spdk_nvme_qpair_process_completions(ctx->qpair, 0);
```

清理上一轮可能残留的 completion。但不如方案 1 彻底，
因为入口清理无法防止当前 pipeline 退出时产生新的残留。

## 7. 验证方法

1. 按 6.1 修改 `src/npu_nvme.c`。
2. 重新编译:
   ```bash
   cd /home/user8/npu-nvme
   ./build.sh
   ```
3. 运行复现脚本:
   ```bash
   cd /home/user8/FusionStor/OnlineTrainer
   ./run_repro.sh
   ```
   预期: EXP-1 和 EXP-2 均通过，不再出现 `cpl does not map to outstanding cmd`，
   read B 在 1 秒内返回。

4. 运行完整测试:
   ```bash
   ./run_test.sh
   ```
   预期: Test 1~6 全部 PASS。

## 8. 当前 Python 侧 workaround

在不改 C 代码的前提下，应用层可以通过以下方式规避：

- **合并多个 tensor 为一个大 tensor，一次性 read/write**。整个生命周期内只调用一次 `read_batch` 即可避开该 bug。
- 代价：需要重新设计显存/NVMe 布局，失去 tensor 级细粒度读写的灵活性。

## 9. 影响评估

| 场景 | 影响 |
|------|------|
| 单次 read | 无影响 |
| 连续多次 read（如 SwapManager 中逐个 tensor 换入） | **严重**，会死锁 |
| checkpoint 一次性写入大量参数后一次性读回 | 不受影响，可绕过 |

## 10. 相关文件

- npu-nvme C 源码: `/home/user8/npu-nvme/src/npu_nvme.c`
- Python backend: `/home/user8/FusionStor/OnlineTrainer/swap_manager/npu_nvme_backend.py`
- 最小复现: `/home/user8/FusionStor/OnlineTrainer/tests/test_read_repro.py`
- 复现 runner: `/home/user8/FusionStor/OnlineTrainer/run_repro.sh`
- 完整测试: `/home/user8/FusionStor/OnlineTrainer/tests/test_npu_nvme_tensor.py`
