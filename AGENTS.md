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

## 5.5 VMM allocator（移植自 MindSpeed SmartSwap）

`csrc/npu_vmm_alloc/` 存放从 MindSpeed master（`mindspeed/ops/csrc/pluggable_allocator/smart_swap`）移植的 VMM pluggable allocator，`bash build.sh` 编译出 `libnpu_vmm_alloc.so`。核心机制：显存按 2MB 物理 chunk（`aclrtMallocPhysical`）管理，大额分配找不到连续块时通过 VMM 重映射（`aclrtMapMem`/`aclrtUnmapMem`）把零散物理 chunk 拼成连续虚拟地址（stitch/fuse），从根上消除 first_fit 碎片。

适配 torch_npu 2.1.0.post8 的关键改动：

1. **缺失 API 剔除**：该版本无 `NPUMemorySwap.h`/`CachingHostAllocator.h`/`OpHook.h`，故未移植 `NPUSwapManager.cpp`/`SwapBindings.cpp`；`DeviceCachingAllocator.cpp`/`PluggableAllocator.cpp` 中对 NPUSwapManager 的引用改为 `VmmSwapBridge.h` 的 stub（swap 开关恒 false，预留后续接 FusionStor swap 后端的钩子）。
2. **recordStream ABI 不兼容**：本版本 `NPUPluggableAllocator` 的 record/erase 回调签名是 `(void*, aclrtStream)`（裸指针），而 SmartSwap 原版是 `(void*, c10_npu::NPUStream)`（按值传类）。直接用会导致 `device_index()` 读出 -1，在 backward 线程 `SetDevice` 崩溃（"device id must be positive!"）。已将 `stream_uses`/`npu_events`/record/erase 全链路改为裸 `aclrtStream`，`EventPool` 改为池化裸 `aclrtEvent`（`AclEvent` 封装 `aclrtCreateEventWithFlag`/`aclrtRecordEvent`/`aclrtQueryEvent`/`aclrtSynchronizeEvent`），`insert_events` 中 device 一律用 `block->device`。
3. **装入方式**：`swap_manager/vmm_allocator.py` 的 `install_vmm_allocator()`，通过 `NPUPluggableAllocator(so, "gmlake_malloc", "gmlake_free")` + `change_current_allocator` + ctypes wire 7 个 fn。**必须在任何 NPU 初始化（set_device/分配）之前调用**，否则 torch_npu 报 "Can't swap an already initialized allocator"。train.py 中由 config `train.vmm_allocator: true` 触发，装在 config 加载后、set_device 前。

**15GB 限额（memory_fraction 0.234）InceptionV3 bs=128 对照实验结论**（2026-08-25）：

| lazy_release | allocator | 结果 |
|---|---|---|
| True | stock | OOM（retry 20 也失败） |
| True | VMM | 同样 OOM |
| False | stock | 5 epoch 全程无 OOM 通过 |
| False | VMM | 5 epoch 全程无 OOM 通过 |

即：当时 OOM 的主因是 **lazy_release 池占住设备内存**（最多 3 块 ×675MB 已 swap-out 的块不 resize(0)，在 14.27GB allowed 硬帽下顶破峰值），而非分配器碎片。`lazy_release: False` 时两种 allocator 都能跑，VMM 的 stitch 在本配置下没有施展场景。建议默认 `lazy_release: False` + `vmm_allocator: True`（VMM 作为底座无副作用，真实碎片压力下 stitch 才介入）。

**已知问题与修复（2026-08-25 第二轮）**：

1. `round_size` 的 `+32B`（上游 GLake 自带）会把恰好 2MB 整数倍的大块请求顶到下一个 2MB chunk，每个活跃大块 allocated 虚高 2MB（训练峰值约几百 MB）。已在 `DeviceCachingAllocator.cpp::round_size` 修复：2MB 对齐按 +32B 之前的原始 size 计算。修复后微测 allocated 与 stock 持平。
2. 残留：`inactive_split_bytes` 统计在拆分/合并路径上记账有误（会出现负值），不影响分配正确性，但 oom_guard 日志的 inactive 列不可信，后续再修。
3. 设计使然：VMM 每个大块独立 VmmSegment，物理 chunk 常驻映射，free 后不主动归还设备（靠 empty_cache/OOM 路径），因此 npu-smi 看到的 HBM 和 reserved 天然比 stock 高——这是用常驻物理内存换 stitch 能力，不是泄漏。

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
├── swap_manager/vmm_allocator.py            # VMM allocator 安装器（train.vmm_allocator 开关）
├── swap_manager/hook.py                     # HookManager 双路径分发
├── swap_manager/npu_nvme_backend.py         # 已适配 public 分支 API
├── csrc/npu_vmm_alloc/                      # VMM pluggable allocator（移植自 SmartSwap，build.sh 编译）
├── csrc/test_vmm_minimal.cpp                # ACL VMM API 最小验证（g++ 直编）
├── csrc/test_naive_allocator.cpp            # 朴素 allocator + change_current_allocator 最小验证
├── tests/test_vmm_allocator_smoke.py        # VMM allocator smoke test
└── docs/SSD_Swap_Hook_Integration.md        # SSD 卸载接口设计文档

/home/user8/npu-nvme/
├── install/lib/libnpu_nvme.so               # public 分支产物
├── install/bin/npu_nvme_api_test            # C 层回归测试
└── build_out/ -> install/                   # 兼容性符号链接
```

## 7. L2 自适应迁移与采样拟合（2026-12）

- OfflineReducer 新增 `migration_policy L2`（别名 `ADAPTIVE`）：L0 零等待候选优先，剩余显存压力按显存收益/同步等待比选择候选，累计等待受 `extra_wait_budget_ratio` 约束。L2 当前只走 NPU-CPU，不生成 SSD 事件。详见 `OfflineReducer/docs/L2_ADAPTIVE.md`。
- `pre_profiling_v2.py` 已改为 NPU Event 计时，输出标记 `backward_only_event_v2`。反向样本不再包含前向，无参数层也必须实测反向；不要把旧版零反向样本与新版混用。
- `pre_profiling/timing_fit.py` 提供 median/MAD 拟合、旧版反向前向扣除及整步 forward/backward 时间校准。拟合后的 hook 文件可直接交给 OfflineReducer。
- `train.py` 支持 `train.max_train_batches` / `max_test_batches` 做限量验证；设置 `train.step_metrics_path` 后输出逐步 JSONL（Event 计时、peak allocated/reserved、swap 统计），用于同阈值 L0/L1/L2 性能对照。

## 8. 迁移运行时优化（2026-12 第二轮）

- CPU 路径公共接口收敛到 `SwapManager.launch_d2h / wait_d2h_and_release / launch_h2d / wait_h2d_finished`，Hook 不再直接选择流或恢复 storage。旧版 SwapTensor 接口仍保留供测试兼容。
- D2H 启动前记录 producer event，避免传输流读取尚未生成的输出。storage resize 必须在 D2H event 完成后执行；`current_stream.wait_event` 本身不能保证 host 侧 resize 安全。
- 默认 `async_release=True`：单一 release worker 等待 event 并 resize，训练线程不阻塞；H2D 和 `clear()` 通过 per-tensor future 等待释放完成。不要在持 manager 锁时等待 future，worker 更新统计也需要该锁。
- 默认 `cache_host_buffers=True`，pinned buffer 按 shape/dtype 跨 batch 复用；`clear()` 先等 release future 和传输流，再回收 buffer。池默认 8GB、每 key 最多 8 块。
- `parallel_transfer_streams=True` 的 D2H/H2D 双流在复杂 L2 计划中出现过首批次挂起，且 L1 性能回退，因此默认 false，仅保留实验开关。
- Hook 的 SSD 归属预计算；probe 输入尺寸来自 config，不再固定 299×299。离线 tensor_id 与 Python `id(tensor)` 不可直接比较，输入归属通过当前 SwapTensor 对象判断。
- `tests/test_swap_manager_runtime.py` 覆盖 manager 接口、异步释放、buffer 复用、梯度和输入 id 映射。

## 9. L0 tensor379 NaN 根因与修复（2026-12）

- 现象：InceptionV3 batch=128 的 L0 在第二个训练 batch 出现 NaN，D2H 每轮 4 次但 H2D 只有 3 次。删除 tensor379 的事件后数值恢复，证明问题不是训练数值不稳定。
- 根因：tensor379 是 `cat_cat_1` 的 Concat 输出。旧离线计划把它的 H2D 放在 **FWD hook 252**，而运行时当时只注册 BWD 预取，导致 tensor379 在 FWD 被释放后始终未恢复，反向读到空 storage。
- OfflineReducer：`clamp_prefetch_to_backward()` 要求反向消费者的 `original_prefetch_index >= N+2`（实际 H2D 时间为 `original_prefetch_index-1`，因此落在 BWD 的 N+1 起）；二次预取回移也使用同一下界。修复后 tensor379 的 H2D 从 FWD 252 改为 **BWD 314**。
- OnlineTrainer：FWD 复用也是合法场景，不能一律拒绝。新增 FWD pre-forward H2D/S2D launch + wait 注册，pre hook 签名使用 `*args` 兼容 forward/backward；launch 先于 wait。BWD 顺序保持原样。
- 回归：`OfflineReducer/tests/test_l0_prefetch_direction.py` 检查所有预取方向和 tensor379；`OnlineTrainer/tests/test_prefetch_direction.py` 实际执行 FWD H2D 并检查 launch/wait 统计。
- 验证配置：`data/Inception/InceptionV3_b128_h299_w299_AscendHook.yaml`。0.225 下六批次 loss 全部有限、每轮 D2H/H2D 均为 4 次；0.22 在第六批 OOM，不再出现 NaN。

## 10. 离线/运行显存对齐与末次释放（2026-12）

- 离线 `GPU_resident_memory_estimation` 会在 tensor 死亡时扣减显存，但旧运行时把已恢复 tensor 保留到 batch clear，导致实际峰值偏离模型。现在 OfflineReducer 对实际迁移的 tensor 生成 `In_gpu -> Not_present` 的 release 事件，HookManager 在末次 backward 消费后调用 `SwapManager.release_device()`。
- BWD hook 必须按 **launch → wait → release** 注册和触发。此前 wait 在 launch 前执行，等价于没有等待；`release_device()` 自身也会对 h2d/s2d 做兜底 wait。
- 预取回移现在检查整个恢复区间加上 tensor 后的峰值，避免只检查首个 hook 而让 `mem_estimate.config` 过度乐观。
- `empty_cache_per_batch=True` 可归还 VMM 完全空闲 segment，但 L0 实测会把中位耗时从约 340ms 拉到约 500ms，只适合诊断跨批次 Reserved 增长，默认关闭。首批 OOM 不能靠它解决。
- 当前 InceptionV3 batch=128 实测：L0 在 0.21 通过（0.205 OOM），L1 在 0.20 通过（0.195 OOM），L2 在 0.21 通过（0.205 OOM）。L0 使用 13.5GB 离线目标、整步校准后的层时间和末次释放，稳定版本见 `data/Inception/InceptionV3_b128_h299_w299_AscendHook.yaml`。
- `train.step_metrics_path` 现在包含 forward/backward 分项 Event 时间。`pre_profiling/export_step_reference.py` 可把稳态 batch 导出为 `timing_fit.py` 的 reference JSON；本次校准系数为 forward 0.8389、backward 0.6361，说明旧采样分别高估约 19% 和 57%。

## 11. 58GB 大规模完整流程（2026-12-10，InceptionV3 batch=512）

- 新增 `pre_profiling/pre_profiling_e2e.py`：在少量完整前反向步骤中记录所有模块的 pre/post NPU Event，输出与 v2 相同格式。大 batch 下不要再用逐层孤立测量，后者在 313 层上耗时不可接受。整模型反向累计值仍需用 `export_step_reference.py` 的在线分项时间缩放校准；本次 forward 系数 1.0178、backward 0.3655。
- batch=512 的纯分析基线为 62.585GB。58GB 上限（`memory_fraction=0.90625`）在线 20 batch：baseline 1078.09ms/53608MB，L0 1181.66ms/54790MB，L1 1794.26ms/46912MB，L2(g54, wait=20%) 1284.08ms/48134MB。全部 loss 有限。
- 结论：58GB 能容纳 baseline 时 baseline 最快；必须迁移时 L0 最快，L1 显存最低，L2(g54) 是性能/显存折中。L2 在 58GB 直接生成只迁移 2 个 tensor，首批 OOM，因此将离线目标降到 54GB 才得到可运行方案。
- 所有报告结果使用 VMM、单 epoch。stock allocator 第三批出现碎片 OOM；VMM 第二 epoch 的 `aclrtUnmapMem` 缺陷仍待修，未纳入本次变量。完整结果在 `test_results_large/InceptionV3_b512_h299_g58/summary.json`，正式配置在 `data/Inception/InceptionV3_b512_h299_g58_*.yaml`。
- `train.save_model: false` 用于批量实验避免重复写权重；`tests/summarize_large_results.py` 汇总离线和在线指标。

## 12. 论文图表与 L2 扫描补充实验（2026-12-11）

- 在 58GB 主实验基础上补充 L2 目标线和等待预算扫描。目标线：52GB=1222.51ms/54056MB，54GB=1284.08ms/48134MB，56GB=1104.53ms/55080MB，58GB 直接生成 OOM。等待预算（54GB 目标）：0%=1189.84ms/50438MB，5%=1206.32ms/51994MB，20%=1284.08ms/48134MB，50%=1280.25ms/54518MB。
- 最优迁移性能改为 **L2 target=56GB, wait=20%**（1104.53ms），优于 L0 的 1181.66ms；最低显存仍为 L1。L2 target=54GB 是当前最低 L2 显存方案。
- 论文图：`test_results_large/InceptionV3_b512_h299_g58/figures/fig1_policy_comparison.pdf`、`fig2_l2_target_tradeoff.pdf`、`fig3_wait_budget_tradeoff.pdf`、`fig4_step_time_curves.pdf`；同步 PNG 位于同目录。表格为 `experiment_results.csv`、`tables.md`、`tables.tex`。
- 绘图入口：`/usr/bin/python tests/plot_large_results.py --base /home/user8/FusionStor/test_results_large/InceptionV3_b512_h299_g58 --warmup 3`。

## 13. 统一语义与 barrier 执行协议（2026-12）

- `pre_profiling/semantic_export.py` 提供整模型 `profile_and_export()`：记录通用 leaf module 的前反向执行、tensor 使用及 NPU Event 时间，按 rank/iteration/microbatch 输出 `semantics.in` 和元数据。Transformer 不依赖 CNN `layers.config`。tensor 仅以弱引用跟踪、单独保存 size，避免采样器延长激活/梯度生命周期并人为抬高峰值。
- 参数和 `persistent_tensors` 进入全局向量表，用于 OfflineReducer 的跨迭代 looped interval。反向 hook 保守关联对应前向输入/输出，因为 PyTorch 不暴露模块的 saved tensor 列表。
- OfflineReducer 配置 `semantics_input_file` 可绕过模型专用 AST 并复用现有调度；新增 `statistics/migration_plan.txt`，launch 行格式为 `issued tensor target barrier_end_time`。
- `swap_manager/migration_state.py` 的 `InMigrationInfo` 按离线 tensor ID 合并重复请求、记录目标/deadline/event/future。CPU 路径 launch/wait 已接入；消费者通过 `ensure_on_device()` 兜底恢复，禁止静默读取空 storage。
- HookManager 同时兼容旧 `prefetch.config` 和新计划。新计划使用通用 leaf-module probe，非 CNN 可传 `probe_input` 保证 dtype/shape 正确。旧方向 clamp、FWD 复用和末次 release 行为保持。
- 回归：`tests/test_semantics_export.py`、`tests/test_migration_state.py`、`OfflineReducer/tests/test_semantics_format.py`、`test_transformer_semantics.py`。协议详见 `OfflineReducer/docs/SEMANTICS_AND_MIGRATION_PLAN.md`。

## 14. BERT 实验与生命周期修正（2026-12）

- `semantics.in` 在 loss 后可包含 `# producer tensor_id kernel_id output_index`。OfflineReducer 只允许真实模块输出进入在线迁移，避免把函数式中间视图或普通输入误绑定到模块输出；无 producer 的旧文件保持兼容。
- `release_device()` 现在记录 consumer event，并在事件完成后 resize，避免计算流尚未完成时 host 提前释放。backward 的 H2D/S2D 等待注册到消费者的 `register_full_backward_pre_hook`，launch 和末次 release 仍在 backward post。
- BERT 全同步与全异步在 FFN 安全候选下均逐步 loss 一致；同步实验用 `sync_mode=True`、`sync_release=True`，异步实验不传这两个开关。
- 实验脚本：`tests/bert_migration_benchmark.py`（profile/offline/run）、`tests/run_bert_study.py`（矩阵）、`tests/plot_bert_results.py`（PDF/PNG/CSV/Markdown/LaTeX）。使用本地随机初始化 HuggingFace BERT 和合成 token，无需下载。
- BERT 的 attention/SDPA 和残差路径包含模块 hook 无法排序的函数式消费者；`bert_migratable_module()` 仅保留 FFN `intermediate.dense`、`intermediate_act_fn`、`output.dense` 输出，避免 FlashAttention/Add 的 `ViewShape overlap`。

## 15. BERT-base 实测结果（2026-12，FFN 安全候选）

- 设置：batch=128、seq=512、20 批次、58GB 硬帽、VMM、全同步迁移；前 3 批次预热。baseline 为 866.832ms / 42264MiB Reserved。
- L0：2364.183ms / 35736MiB；L1：2542.316ms / 26196MiB（显存降低 38.04%）；L2 g40：2455.264ms / 36302MiB；L2 g44：2095.410ms / 36686MiB，是最快 L2。
- L2 目标线 28/32/36/40/44GB 全部通过。所有迁移结果与 baseline 的逐步 loss 最大绝对误差不超过 2.99e-07。
- 图表和报告：`test_results_large/BertBase_b128_s512_g58/figures/` 与 `EXPERIMENT.md`。离线估计仍明显高于在线 Reserved，实验结论以在线数据为准。

## 16. BERT 异步迁移结果（2026-12）

- 异步 L0：1583.199ms / 40900MiB；异步 L1：1700.918ms / 43032MiB；异步 L2 g44：1288.062ms / 40900MiB。相较全同步分别提速约 1.49×、1.49×、1.63×。
- 异步 28/32/36/40/44GB L2 全部完成 20 批次，逐步 loss 最大误差 2.39e-07，无 OOM、NaN 或非法地址。
- 异步 VMM Reserved 不等于同步曲线：L1 异步高于 baseline，不能宣称其显存收益；全同步 L1 仍最低。批次末 `empty_cache` 开销不纳入正式配置。
- 异步报告与图表：`test_results_large/BertBase_b128_s512_g58_async/EXPERIMENT.md`、`figures/fig4_bert_sync_async_comparison.pdf`。

## 17. 异步显存阈值分析与优化（2026-12）

- 异步 allocated 与 Reserved 同步升高，不是单纯 VMM cache：D2H release 与 H2D restore 在不同 tensor 上重叠；前向异步计算明显更快，反向则主要受恢复/分配影响。
- `drain_d2h_before_h2d=True` 在首次 H2D 前完成本批所有 D2H release，统计 `d2h_drain_count/d2h_drain_ms`。短测有效但长测不足，证明该重叠只是部分原因。
- `max_h2d_inflight` 可限制计划恢复并发，消费者处 `ensure_on_device(force=True)` 保证正确性；0/4/8 路实验不优于 D2H 屏障，非默认配置。
- 最优折中为 L2 g44 + drain + `reserved_cache_target_gb=28`：1515.691ms / 38788MiB，较全同步快 1.38×，Reserved 仅高 2102MiB。L0/L1 优化后分别为 1626.575ms/39172MiB、1698.923ms/40344MiB；全同步 L1 仍是最低显存。
- 阈值回收只在 `memory_reserved > target` 时调用 `empty_cache`，避免每批固定回收抵消异步收益。完整分析见 `test_results_large/BertBase_b128_s512_g58_async_cache28/EXPERIMENT.md`。

## 18. BERT Q/K/V 扩展与显存优化（2026-12）

- 无迁移峰值出现在最后一层 `output.LayerNorm` 前向末端，约 40.7GiB；仅迁移 FFN 的候选覆盖不足。Q/K/V 可迁移，但 D2H 必须延后到 attention.output.dense 前向完成后，H2D barrier 必须位于 attention.output.dense 反向之前一个 hook，避免 SDPA 前后向使用空 storage。
- `attention.output.dense` 仍不迁移，因为残差 Add 不在模块 hook 生命周期内。视图共享 storage 使用弱引用列表归并，避免 transpose 导致 tensor ID 重复。
- 最终 Q/K/V + D2H drain + Reserved=28GiB 阈值回收：L0=1213.432ms/38788MiB，L1=1649.935ms/37444MiB，L2 g44=1553.403ms/38212MiB；均比全同步快且 loss 最大误差不超过 2.39e-07。
- L0 是当前综合首选；L2 g44 仅比同步同配置高 1526MiB；同步 L1 仍保持最低 Reserved。
- 详见 `test_results_large/BertBase_b128_s512_g58_async_attention_cache28/EXPERIMENT.md`。


## 19. BERT L2 target/wait 参数敏感性（2026-12-17）

- `tests/bert_l2_sensitivity.py` 联合扫描 28/36/44GB 与 0/5/20/50% 等待预算，按迁移计划 SHA-256 去重，输出 PDF/PNG、CSV、Markdown 和 summary JSON。失败和部分 JSONL 不得当成成功结果；`PhyBlock Construct Failed` 归为 OOM，时间戳备份保留。
- 12 组均完成 20 批次，loss 最大误差 2.39e-07。标称 17.5GB/s 网格最快/最优折中为 T44_W05=1164.031ms/37828MiB，最低 Reserved 为 T44_W20=1556.408ms/37636MiB。T44_W00 与 T44_W05 是同一零等待计划的重复运行。
- 去重 Spearman：离线 stall/在线时间 0.5427，离线 peak/在线 Reserved -0.8438。离线低 peak 不能用于在线显存排名；离线 stall 并列时增加迁移量次级指标，性能候选与在线最快计划一致。
- `tests/npu_cpu_link_benchmark.py` 实测 256MiB pinned D2H/H2D=19.455/21.511GB/s。按较慢方向 19.454551GB/s 重建后 12 个计划全部改变；T44_W00=1209.837ms/37444MiB，而离线显存候选 T28_W50=2712.965ms/41668MiB。结论是“硬件感知离线候选 + 少量在线锚点”，不能纯离线保证最优。
- VMM 连续进程无冷却时出现间歇 `PhyBlock Construct Failed`；每次运行前冷却 30 秒后 12 组第一次重试全部通过。批量 VMM 实验默认 `--cooldown-seconds 30`，不要把首轮瞬态失败当成参数本身 OOM。
- 完整证据：`test_results_large/BertBase_b128_s512_g58_l2_sensitivity/EXPERIMENT.md`、`figures/summary.json`、`hardware_validation.json`。
