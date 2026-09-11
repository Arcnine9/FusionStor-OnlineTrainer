# VMM 显存分配器技术报告

## 1. 目标与问题背景

PyTorch 默认的 caching allocator 以"段（segment）"为单位向驱动申请整块连续显存，内部再做 first-fit 切分复用。训练中张量尺寸不一、释放顺序交错，长期运行后缓存里积累大量**互不连续的小空闲段**——总空闲量足够，但没有一段连续空间能满足大额申请，于是 OOM。这就是典型的显存碎片问题。

VMM（Virtual Memory Management）分配器的核心思路：**把"物理显存"和"虚拟地址"解耦**。物理显存按固定粒度（2MB）chunk 管理，虚拟地址空间可以任意保留；需要大块连续内存时，不必要求物理上连续——把若干零散物理 chunk 映射到一段连续虚拟地址即可。碎片由此在根上被消除。

代码位置：`OnlineTrainer/csrc/npu_vmm_alloc/`（C++，编译产物 `libnpu_vmm_alloc.so`），装入器为 `OnlineTrainer/swap_manager/vmm_allocator.py`。

## 2. 实现方式

### 2.1 装入机制：替换进程级分配器

通过 torch_npu 的 `NPUPluggableAllocator` 机制装入自研 `.so`：

- `.so` 导出 `gmlake_malloc` / `gmlake_free` 作为分配/释放入口，另导出 init、empty_cache、memory_fraction、get_device_stats、reset_peak_stats、record_stream、erase_stream 七个函数，通过 setter 注册进 allocator vtable；
- **必须在第一次 NPU 分配之前完成替换**（train.py 在 config 加载后、`set_device` 前调用，config 开关 `train.vmm_allocator: true`），否则报 "Can't swap an already initialized allocator"；
- 装入后对上层完全透明：PyTorch 所有 tensor 分配都走新分配器，`torch.npu.memory_stats()` 等统计接口照常工作。

### 2.2 VMM 三层地址模型（`NPUVmmApi.h`）

| 层 | 结构 | 对应 ACL 接口 |
|---|---|---|
| 物理层 | `PhyBlock`：2MB 物理 chunk | `aclrtMallocPhysical`（PINNED + HBM_HUGE）/ `aclrtFreePhysical` |
| 虚拟层 | `VirDevPtr`：一段保留的连续虚拟地址 | `aclrtReserveMemAddress` / `aclrtReleaseMemAddress` |
| 映射层 | `VirBlock`：把一个物理 chunk 映射到虚拟地址的某偏移 | `aclrtMapMem` / `aclrtUnmapMem` |

三者组合成 `VmmSegment`：一组物理 chunk + 一段连续虚拟地址 + 映射关系。段支持 `split()`（按 chunk 边界切成两段，各自持有自己的 chunk 向量）和 `remerge()`（虚拟地址相邻时合并回去），且每个 `PhyBlock` 记录 `mapped_blocks`——它被哪些逻辑块引用，这是跨块共享物理 chunk 的记账基础。

### 2.3 分配器主体（`DeviceCachingAllocator.cpp`，约 1600 行）

沿用 PyTorch caching allocator 的块池框架，并按 VMM 特性扩展：

- **块池分级**：small pool（≤1MB 请求，打包进 2MB 缓冲块）、large pool（>1MB，2MB 粒度对齐）、`free_fused_blocks`（融合块池，按大小排序）、`fragmented_free_fused_blocks`（物理 chunk 被其他块部分占用的融合块，按流分组）。
- **malloc 级联策略**（逐级降级，全部失败才报 OOM）：
  1. `get_free_block`：池内 best-fit（按 stream + size 有序）查找空闲块；找到偏大块时按 `should_split` 切分，余量回池；
  2. `get_fused_fragmented_blocks`：**碎片融合**——单个空闲块都不够大时，把多个空闲块的物理 chunk 收集起来，`stitch_block` 用它们构造一个新 `VmmSegment`（保留一段连续虚拟地址，把 chunk 逐个 map 进去），得到一个逻辑上连续的大块。**零数据拷贝，纯页表操作**；融合前会把最后一块按 2MB 粒度精确切到刚好够用，不浪费；
  3. `realloc_block`：池里没有可融合的碎片时，新申请物理 chunk 建段（带重试：设备有空闲但碎片池够大时先触发 GC 再试，最多 3 轮）；
  4. 仍失败则释放缓存块（`release_available_cached_blocks` / `release_cached_blocks`）后重试。
- **free / 回收**：块释放后标记物理 chunk 为 free，与前后相邻空闲块 `try_merge_blocks` 合并（要求双方物理 chunk 未被多个块共享），合并时 `remerge` 虚拟段，保持大块可用。
- **跨流安全**：`recordStream` 记录块被哪些流使用；释放时若存在跨流引用，在每条使用流上 record 一个事件（`EventPool` 池化复用裸 `aclrtEvent`，避免反复创建销毁），事件全部完成前块不入池复用；每次 malloc 入口 `process_events()` 批量收割已完成事件。
- **GC 兜底**：融合块占用的虚拟地址空间有累积上限（`autoGC`，默认 3000GB 累计融合量），超限或分配失败时 `garbage_collect_fused_blocks` 拆解长期不用的融合块，物理 chunk 归还驱动。

### 2.4 可调参数（环境变量）

- `vmmDefragment`（默认 1）：VMM 碎片整理总开关，置 0 退化为普通段式分配器（可用于 A/B 对比）；
- `fragLimit`（默认 16MB）：只有 ≥ 此大小的请求才走融合/碎片路径，小块不值得页表开销；
- `reuseLimit`（默认 1.0）：复用融合块时允许的大小宽松度；
- `reAlloc` / `defragLevel` / `autoGC` / `gc_thresh` / `split_limit`：分配与 GC 策略微调。

## 3. 关键优化点与验证

- **精确 2MB 对齐修复**：原实现对齐前先做 `size + 32B`，恰好 2MB 整数倍的大块请求会被顶到下一个 chunk，每个活跃大块虚占 2MB，训练峰值 allocated 虚高几百 MB。已修复为按原始请求大小对齐（commit `f140752`）。
- **recordStream ABI 兼容**：本机 torch_npu 2.1.0.post8 的 pluggable allocator 回调传的是裸 `aclrtStream`，原实现按封装类接收，backward 线程上会 `SetDevice(-1)` 崩溃；全链路已改为裸 `aclrtStream`，事件机制同步改为池化裸 `aclrtEvent`。
- **验证结果**：Inception V3 / bs=128 / `memory_fraction=0.215`（约 14GB 上限）下，L1（Unlimited 同步迁移）与异步（AscendHook）两种模式均 2 epoch + 2 次 test 全程无 OOM、无 NaN。此前同等规模下默认分配器配合 lazy-release 在 fraction 0.234 即 OOM。**VMM 使可运行的显存下限明显下探**，验证了碎片融合的实际收益。

## 4. 与 SmartSwap 的差异

本实现的分配器内核源自 MindSpeed SmartSwap，但有以下不同：

1. **不含其交换子系统**：SmartSwap 的 NPUSwapManager 依赖 `NPUMemorySwap.h`、`CachingHostAllocator.h`、`OpHook.h` 等头文件，本机 torch_npu 2.1.0.post8 未提供，故未移植；只保留其 VMM 分配器这一最底层。交换功能仍由 FusionStor 自己的 hook 层（SwapManager/AscendHook）承担，分配器侧预留了 `VmmSwapBridge.h` 桩接口，将来可在 allocator 层做 OOM 重定向（malloc 失败时直接触发换出再重试，而不是抛异常到 Python 层）。
2. **无 Megatron 依赖**：剥掉了 SmartSwap 中对 Megatron-LM 框架的耦合部分，只依赖 PyTorch + torch_npu 公开接口。
3. **两处我们独有的修复/适配**：recordStream ABI 修复与事件池重写（针对本机 torch_npu 版本）；round_size 的 2MB 对齐修复（上游此 bug 仍在）。
4. **集成方式不同**：SmartSwap 面向大模型训练框架做自动注入；我们是显式 config 开关（`train.vmm_allocator`），在 train.py 启动早期装入，与 FusionStor 的 swap hook、test 阶段梯度门控协同工作。
