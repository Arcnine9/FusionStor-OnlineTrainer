# NPU-NVMe 迁移功能测试与实现知识

> 记录 npu-nvme public 分支与 FusionStor/OnlineTrainer 集成测试中的关键发现，供后续开发/调试迁移功能时参考。

---

## 1. 背景

- npu-nvme 仓库已切换到 `public` 分支，产物安装目录从旧版的 `build_out/` 改为 `install/`。
- 为兼容 FusionStor/OnlineTrainer 中硬编码的 `build_out/lib/libnpu_nvme.so` 路径，创建了 `build_out/` 到 `install/` 的符号链接。
- public 分支 C API 前缀从 `npu_nvme_transfer_*` 变为 `npu_nvme_*`，`FusionStor/OnlineTrainer/swap_manager/npu_nvme_backend.py` 已做对应适配。

## 2. 核心结论：迁移/resize/restore 操作本身不破坏 PyTorch 计算图

在严格控制变量（固定 `torch.manual_seed`）的对比测试中发现：

- 对中间激活执行 `write(NVMe/CPU) -> storage.resize_(0) -> storage.resize_(size) -> read back` 这一整套操作，**本身不会破坏 autograd 计算图**。
- 迁移前后 tensor 的 `data_ptr`、`storage_ptr`、`version`、`grad_fn` 均保持稳定；恢复后的数据与迁移前完全一致。
- 关键在于**时机**：必须在 tensor 被前向计算消费完之后、反向计算需要它之前完成 swap。

### 正确时间线示例

```python
h1 = model[0](x)
h  = model[1](h1)
h2 = model[2](h)          # h 已被 forward 消费完毕

# 此时对 h 做 migrate -> resize(0) -> resize back -> restore，期间不做其他计算
migrate(h)

h2_relu = model[3](h2)
out = model[4](h2_relu)
loss = out.sum()
loss.backward()             # backward 到 model[2] 时会使用恢复后的 h
```

如果提前在 `model[2](h)` 之前对 `h` 做 resize，则 `model[2]` 的前向会读到错误/无效数据，导致结果不一致。之前测试出现“破坏计算图”的假象，部分原因是 CPU RNG 种子未固定导致 baseline 与迁移分支权重/输入不同。

## 3. 可复用测试

### 3.1 基础 API + 带宽测试

```bash
cd /home/user8/FusionStor/OnlineTrainer
bash run_test.sh
```

对应脚本：
- `tests/test_npu_nvme_tensor.py`
- 覆盖 Host->NVMe、NPU->NVMe->NPU 往返、`sync_meta_io`、1/4/16/64 MB 带宽测试。

### 3.2 迁移语义测试

```bash
cd /home/user8/FusionStor/OnlineTrainer
bash run_autograd_test.sh
```

对应脚本：
- `tests/test_npu_nvme_autograd.py`
- 对比 baseline、CPU 显式迁移、NVMe 显式迁移三者的 loss 与梯度，验证迁移操作是否破坏图。

### 3.3 SwapManager 集成测试

```bash
cd /home/user8/FusionStor/OnlineTrainer
# 无需 root：CPU + 软件模拟 SSD 路径
/usr/bin/python tests/test_swap_manager_integrated.py

# 需要 root：额外跑真实 NVMe 路径
sudo bash -c "
    source /home/user8/Ascend/ascend-toolkit/set_env.sh
    export LD_LIBRARY_PATH=/home/user8/npu-nvme/install/lib:\$LD_LIBRARY_PATH
    export PYTHONPATH=/home/user8/FusionStor/OnlineTrainer:\$PYTHONPATH
    /usr/bin/python tests/test_swap_manager_integrated.py
"
```

对应脚本：
- `tests/test_swap_manager_integrated.py`
- 验证 `SwapManager` + `SwapTensor`（CPU）和 `SwapTensorSSD`（NVMe）完整生命周期，并验证 restore 后 autograd 仍能正确回传梯度。

### 3.4 HookManager 双路径分发测试

```bash
cd /home/user8/FusionStor/OnlineTrainer
bash run_hook_dispatch_test.sh
# 或
/usr/bin/python tests/test_hook_manager_dispatch.py
```

对应脚本：
- `tests/test_hook_manager_dispatch.py`
- 使用 tiny MLP + 软件 FakeNVMEBackend，验证 `HookManager` 根据 `prefetch.config` 中的事件类型自动选择 CPU 路径（`d2h/h2d`）或 SSD 路径（`d2s/s2d`），并完成一轮 forward/backward。

## 4. 环境注意事项

### 4.1 sudo 与大页

SPDK 初始化需要访问 `/dev/hugepages`，当前该目录为 root 所有，因此测试脚本使用 `sudo` 启动 Python。不要修改 `/dev/hugepages` 权限（`chmod 1777` 会在多用户共享服务器上带来安全风险）。

### 4.2 可复现性：种子设置

`nn.Linear` 的 weight 初始化和 `torch.randn` 都走 **CPU RNG**，因此测试固定种子时必须用：

```python
torch.manual_seed(42)   # 模型权重
torch.manual_seed(43)   # 输入 x
```

使用 `torch.npu.manual_seed` 无法固定 CPU 初始化，会导致不同 run 之间权重/输入不同，误判为迁移破坏图。

### 4.3 Python 解释器选择（sudo 场景必读）

虽然 shell 提示符显示为 conda `ms_2.5` 环境，但本机 **`torch` / `torch_npu` 实际安装在系统路径**：

- `/usr/local/lib64/python3.9/site-packages/torch`
- `/usr/local/lib64/python3.9/site-packages/torch_npu`

对应的可用解释器是 **`/usr/bin/python`**（系统 Python 3.9）。`sudo` 启动的新 shell 中 `HOME=/root`，但系统 Python 仍能通过默认 sys.path 找到 `/usr/local/lib64/python3.9/site-packages` 下的包。

而 `/root/miniconda3/envs/ms_2.5/bin/python` 的 sys.path **不包含** `/usr/local/lib64/python3.9/site-packages`，因此在 sudo 下会报：

```text
ModuleNotFoundError: No module named 'torch'
```

**结论**：所有需要 root/SPDK 的脚本（如 `run_ssd_async_real_test.sh`、`run_swap_manager_test.sh`）统一使用 `/usr/bin/python`，不要改成 conda 环境的 Python。

### 4.4 常见非致命警告

运行时出现以下信息属于正常，不影响功能：

- `Warning: The /home/user8/Ascend/ascend-toolkit/latest owner does not match the current owner.`  
  原因：sudo 后以 root 运行，CANN 目录属主为 user8。
- `Invalid opts->opts_size 0 too small, please set opts_size correctly`  
  SPDK/DPDK 初始化参数校验提示。
- `EAL: '-c <coremask>' option is deprecated`  
  DPDK 弃用参数提示。

## 5. 实现迁移功能时的参考要点

1. **不要在 tensor 仍被前向需要时 resize(0)**，否则后续前向读到的是空/无效 storage。
2. **restore 时必须写回原 tensor 对象**（保持 `grad_fn`、version counter、shape/stride 不变），而不是返回一个新的 `torch.empty`。autograd 保存的是原 tensor 的引用，新对象无法替代。
3. **同步点**：当前 npu-nvme backend 的 `write_tensor` / `read_tensor` 是阻塞调用（等待 SPDK completion），因此调用后数据已落盘/已回 NPU。若未来改为异步，需在 resize(0) 前确保 D2H 完成，在继续反向/前向前确保 H2D 完成。
4. **迁移介质**：CPU pinned memory 和 NVMe SSD 在本测试中都验证通过；NVMe 路径可提供更大容量，CPU 路径延迟更低。
5. **SwapManager 双路径**：`SwapManager` 现在同时维护 `_swap_tensors`（CPU）和 `_swap_tensors_ssd`（NVMe）。`HookManager` 根据事件类型 `d2h/wait_d2h/h2d/wait_h2d` 走 CPU 路径，根据 `d2s/wait_d2s/s2d/wait_s2d` 走 SSD 路径，二者互为 peer，不互相干扰。
6. **HookManager 事件分发**：forward hook 负责 `extract` + `d2h` + `d2s`；pre_forward hook 负责 `wait_d2h` + `wait_d2s`；backward hook 负责 `h2d` + `s2d` 和 `wait_h2d` + `wait_s2d`。实现时 CPU 与 SSD 使用完全独立的接口：`_launch_d2h` / `_launch_d2s`、`_launch_h2d` / `_launch_s2d`、`_wait_d2h_and_release` / `_wait_d2s_and_release`、`_wait_h2d` / `_wait_s2d`，详见 `docs/SSD_Swap_Hook_Integration.md`。
7. **SSD 异步/同步可切换**：`SwapManager(..., ssd_async_mode=True)` 时，`launch_d2s` / `launch_s2d` 立即返回，同步点在 `wait_d2s` / `wait_s2d`；`ssd_async_mode=False` 时走同步阻塞调用。当前 C API 本身阻塞，异步模式由 Python 层 `ThreadPoolExecutor` 包装实现。`tests/test_ssd_async.py` 用带延迟的 Fake Backend 专门验证了这一语义。
8. **API 前缀**：public 分支使用 `npu_nvme_init`、`npu_nvme_write_batch`、`npu_nvme_read_batch` 等，不再带 `transfer_` 前缀；`npu_nvme_get_total_blocks` 返回的是总字节数。

## 6. 相关文件

```text
/home/user8/FusionStor/OnlineTrainer/
├── run_test.sh                              # 基础 API + 带宽测试入口
├── run_autograd_test.sh                     # 迁移语义测试入口
├── run_swap_manager_test.sh                 # SwapManager 集成测试入口（sudo）
├── run_hook_dispatch_test.sh                # HookManager 双路径分发测试入口
├── tests/test_npu_nvme_tensor.py            # 基础 API / 带宽测试
├── tests/test_npu_nvme_autograd.py          # 迁移语义测试
├── tests/test_swap_manager_integrated.py    # SwapManager CPU + SSD 集成测试
├── tests/test_hook_manager_dispatch.py      # HookManager CPU/SSD 分发测试
├── tests/test_ssd_async.py                  # SSD 异步/同步语义测试（fake backend）
├── tests/test_ssd_async_real.py             # SSD 异步语义测试（真实 NVMe，需 sudo）
├── run_ssd_async_test.sh                    # SSD 异步语义测试入口（fake backend）
├── run_ssd_async_real_test.sh               # SSD 异步语义测试入口（真实 NVMe，需 sudo）
├── swap_manager/swapManager.py              # SwapTensor / SwapTensorSSD / SwapManager
├── swap_manager/hook.py                     # HookManager 双路径分发
├── swap_manager/npu_nvme_backend.py         # 已适配 public 分支 API
└── docs/SSD_Swap_Hook_Integration.md        # SSD 卸载接口设计文档

/home/user8/npu-nvme/
├── install/lib/libnpu_nvme.so               # public 分支产物
├── install/bin/npu_nvme_api_test            # C 层回归测试
└── build_out/ -> install/                   # 兼容性符号链接
```
