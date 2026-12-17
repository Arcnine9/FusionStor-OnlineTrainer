# <center>通过深度残差网络进行图像分类（pytorch网络多网络集成配置）</center>

## 简介

本项目基于 PyTorch 实现多网络图像分类，支持 **NPU (Ascend)** 加速。开发者只需填写数据集地址、图像预处理大小、模型保存地址等基础配置，即可启动训练。

### 支持的网络

- ResNet 系列：ResNet18 / ResNet34 / ResNet50 / ResNet101 / ResNet152
- InceptionV3

### 关键特性

1. **NPU (Ascend) 加速**：针对昇腾芯片优化，支持显存硬限制与异步数据传输
2. **向量迁移 (Vector Transfer)**：通过 Module Hook 自动捕获输出张量，实现 GPU↔CPU 异步数据迁移，降低峰值显存占用
3. **显存分析 (`--mem-profile`)**：Batch 级显存采样，输出 `mem_trace.jsonl` 用于分析各阶段显存峰值
4. **层时间预采样 (`--pre-profiling`)**：训练前自动测量各层前向/反向传播时间，生成 `hook_profiling.txt` 供 C++ 离线分析器使用
5. **FX 转换**：自动将 `F.relu`、`out+identity`、`F.max_pool2d` 等函数式操作封装为可 Hook 的 `nn.Module`，提升可观测性

---

## 环境要求

- Python 3.7+
- PyTorch + torch_npu（昇腾适配版）
- torchvision
- PyYAML
- NPU 驱动与 CANN 环境

确认 NPU 可用：
```bash
npu-smi info
python -c "import torch; import torch_npu; print(torch.npu.is_available())"
```

---

## 配置文件

项目提供两个预设配置文件，分别对应不同模型：

| 配置文件 | 模型 | 输入尺寸 |
|----------|------|----------|
| `Inception_config.yaml` | InceptionV3 | 299×299 |
| `ResNet_config.yaml` | ResNet152 | 224×224 |

### 配置示例（ResNet_config.yaml）

```yaml
# 配置
net: ResNet152  # 网络模型选择(ResNet18, ResNet34, ResNet50, ResNet101, ResNet152, InceptionV3)
class_path: /models/train7_data/DNN_data/classes.txt  # 标签文件路径
width: 224
height: 224
train:
  epoch: 5  # 遍历数据集次数
  pre_epoch: 0  # 定义已经遍历数据集的次数
  batch_size: 128  # 批处理尺寸(batch_size)
  lr: 0.001  # 学习率
  train_data: /models/train7_data/DNN_data  # 训练集路径
  test_data: /models/train7_data/DNN_data  # 训练集路径
  is_gpu: True  # 是否使用gpu
  num_workers: 128  # 并行处理数据进程数
  out_model_path: /models/train7_data/DNN_data/model  # 网络模型保存地址
  rotating: False # 训练过程是否进行图片随机旋转
  prof_path: /models/train7_data/DNN_data/prof  # 训练过程性能分析数据保存地址
  hook_verbose: False  # 是否打印性能分析数据
  enable_vector_transfer: True  # 是否启用向量传输

test:
  model_path: /models/train7_data/DNN_data/model  # 测试所用的模型路径
  is_gpu: True  # 是否使用gpu
```

### 配置项说明

| 配置项 | 说明 |
|--------|------|
| `net` | 网络模型，可选 ResNet18/34/50/101/152、InceptionV3 |
| `width` / `height` | 输入图像预处理尺寸 |
| `train.epoch` | 总训练轮数 |
| `train.batch_size` | 批大小 |
| `train.enable_vector_transfer` | 是否启用向量迁移（Hook 系统） |
| `train.hook_verbose` | 是否打印 Hook 详细日志 |
| `train.out_model_path` | 模型保存目录（必须已存在） |

---

## 训练

### 基础训练

```bash
# 使用 ResNet152 配置
python train.py --config ResNet_config.yaml

# 使用 InceptionV3 配置
python train.py --config Inception_config.yaml
```

### 命令行参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--config` | str | `./config.yaml` | 配置文件路径 |
| `--debug` | flag | `False` | 启用调试模式（同步等待，详细日志） |
| `--sync-mode` | flag | `False` | 启用完全同步迁移模式（launch_d2h/h2d 后立即阻塞） |
| `--mem-profile` | flag | `False` | 启用 batch 级显存分析（输出到 `mem_trace.jsonl`） |
| `--pre-profiling` | flag | `False` | 启用预分析：训练前对各层前向/反向时间采样 |
| `--pre-profiling-config` | str | `pre_profiling/layers.config` | pre-profiling 使用的层配置文件 |
| `--pre-profiling-runs` | int | `5` | pre-profiling 正式测量次数 |
| `--pre-profiling-warmup` | int | `2` | pre-profiling 预热次数 |

### 进阶示例

**1. 调试模式（同步 + 详细日志）**
```bash
python train.py --config ResNet_config.yaml --debug --sync-mode
```

**2. 显存分析**
```bash
python train.py --config ResNet_config.yaml --mem-profile
```
分析结果输出到 `mem_trace.jsonl`，包含每个 batch 的 `zero_grad`、`fwd_peak`、`fwd_post`、`bwd_peak`、`clear` 五个采样点。

**3. 训练前预采样（Pre-Profiling）**
```bash
python train.py --config ResNet_config.yaml \
    --pre-profiling \
    --pre-profiling-config pre_profiling/layers.config \
    --pre-profiling-runs 5 \
    --pre-profiling-warmup 2
```
- 采样完成后自动进入训练流程
- 结果输出到 `pre_profiling/module_profiling.txt`（详细）和 `pre_profiling/hook_profiling.txt`（供 C++ 离线分析）

**4. 全功能开启（调试 + 显存分析 + 预采样）**
```bash
python train.py --config ResNet_config.yaml \
    --debug --sync-mode --mem-profile \
    --pre-profiling --pre-profiling-runs 1 --pre-profiling-warmup 1
```

### 数据集拆分

```bash
python split_dataset.py
```
该脚本可对数据集进行训练集和测试集拆分。

---

## 向量迁移与 Hook 系统

当 `enable_vector_transfer: True` 时，训练流程会自动：

1. **FX 转换**：通过 `swap_manager.module_transfer.replace_functional` 将函数式操作（如 `F.relu`、`out+identity`）替换为可 Hook 的 `nn.Module`
2. **注册 Hooks**：`HookManager` 为指定模块注册 forward hook，捕获输出张量
3. **异步迁移**：`SwapManager` 管理张量生命周期，在 forward 后将张量异步迁移到 CPU，backward 前迁回 NPU，降低峰值显存
4. **事件同步**：通过 NPU 事件（event）保证迁移与计算的正确时序

Hook 系统支持的模块类型：
- `nn.Conv2d`, `nn.Linear`, `nn.BatchNorm2d`
- `nn.ReLU`, `nn.ReLU6`, `nn.LeakyReLU`
- `nn.MaxPool2d`, `nn.AdaptiveAvgPool2d`
- FX 替换后的自定义模块：`ReLU`, `Add`, `Cat`, `AvgPool2d`, `MaxPool2d`

### 迁移运行时优化

SwapManager 提供跨 batch pinned buffer 池、独立 release worker，以及
`launch_d2h / wait_d2h_and_release / launch_h2d / wait_h2d_finished` 公共接口。
CPU D2H 会先等待 producer event；storage 释放在 worker 中等待 event 后执行，
H2D 和 batch clear 会按 tensor 等待释放完成。buffer 只在传输流同步后回收复用。
FWD 复用和 BWD 预取均已支持：FWD 在 pre-forward launch/wait，BWD 使用
backward hook；反向消费者的离线预取点会被约束到反向区间。BWD 严格按
launch → wait → release 执行，末次消费的 tensor 不再保留到 batch 结束。

```yaml
train:
  parallel_transfer_streams: false # 默认单流；双流仅作实验开关，复杂计划可能挂起
  async_release: true              # release worker 异步等待 D2H 并释放 storage
  cache_host_buffers: true         # 复用 pinned buffer
  host_cache_gb: 8.0               # 主机缓存上限，不影响 NPU 显存硬帽
```

### L2 自适应 NPU-CPU 迁移

L2 由 OfflineReducer 的 `migration_policy L2` 生成，在零等待迁移不足时，按显存
收益/同步等待比选择额外候选，并受 `extra_wait_budget_ratio` 总预算约束。算法与
输出说明见 `../OfflineReducer/docs/L2_ADAPTIVE.md`。

仓库提供 InceptionV3 batch=128 的示例：

```bash
python train.py --config data/Inception/InceptionV3_b128_h299_w299_L2.yaml
```

该示例默认只跑 3 个训练 batch，并通过 `step_metrics_path` 输出 Event 耗时和
peak allocated/reserved。正式训练时删除 `max_train_batches`、
`max_test_batches`、`step_metrics_path` 三项即可。批量性能实验可设置
`save_model: false`，避免每个策略重复写出模型权重。

### L2 参数敏感性与硬件感知选参

`GPU_memory_size_GB` 是离线调度目标，不是在线 Reserved 的硬保证；
`extra_wait_budget_ratio` 限制离线估计的同步等待占整步计算时间的比例。两者应通过
`tests/bert_l2_sensitivity.py` 联合扫描，而不是分别调参。先用大张量同步拷贝测量链路，
再把输出中的 `recommended_CPU_PCIe_bandwidth_GBps` 填入离线配置：

```bash
/usr/bin/python tests/npu_cpu_link_benchmark.py \
  --device 2 --size-mb 256 --output /tmp/npu_cpu_link.json

/usr/bin/python tests/bert_l2_sensitivity.py run \
  --base ../test_results_large/BertBase_b128_s512_g58_l2_sensitivity \
  --targets 28 36 44 --wait-ratios 0 0.05 0.2 0.5 \
  --cpu-bandwidth-gbps 17.5 --system-latency-us 45 \
  --batches 20 --device 2 --retries 3 --cooldown-seconds 30
```

带宽和延迟应填写当前机器 pinned NPU↔CPU 通路的实测值，它们会改变离线候选、
等待预算和迁移计划。汇总结果按迁移计划 SHA-256 去重，并给出性能、显存和折中三类
**离线候选**。由于 VMM cache、异步重叠和采样误差，离线 stall/peak 不能直接当成在线
耗时/Reserved，也不能保证纯离线排名就是最优；先对 `online_calibration_anchors`
中的少量候选做在线校准，再验证最终配置。连续启动 VMM 进程可能出现物理块尚未回收
导致的 `PhyBlock Construct Failed`，网格默认在每次运行前冷却 30 秒并保留失败日志。

本次 12 组完整结果见 `../test_results_large/BertBase_b128_s512_g58_l2_sensitivity/EXPERIMENT.md`：
标称网格最快为 1164.031ms/37828MiB，实测带宽重建方案为 1209.837ms/37444MiB。

L0 tensor379 NaN 修复版可用以下配置做六批次数值回归（`memory_fraction=0.21`）：

```bash
python train.py --config data/Inception/InceptionV3_b128_h299_w299_AscendHook.yaml
```

---

## Pre-Profiling（层时间预采样）

为配合 OfflineReducer 进行离线内存分析，需要预先测量各层的前向/反向传播时间。

### 快速命令（独立运行）

```bash
cd pre_profiling

# 1. 准备 layers.config（必须使用 hook_id 正确的 layers_end.config）
cp ../../OfflineReducer/results/ResNet152/Ascend/statistics/layers_end.config ./layers.config

# 2. 运行预采样（快速验证模式）
python pre_profiling_v2.py layers.config \
    --model resnet152 \
    --device 7 \
    --runs 1 \
    --warmup 1 \
    --hook-output hook_profiling.txt

# 3. 生成的 hook_profiling.txt 可直接供 OfflineReducer 使用
```

更多参数与说明见 [`pre_profiling/readme.md`](pre_profiling/readme.md)。

---

## 测试主要代码解析（可根据自己的需求自行修改）

```python
"""遍历文件夹"""
root = "H:/geetest_word_label/notfind/**"  # 需要测试的图片文件夹地址

with torch.no_grad():
    for dirpath, dirnames, filenames in os.walk(root):
        for filepath in filenames:
            path = os.path.join(dirpath, filepath).replace('\\', '/')
            images = Image.open(path)
            images_t = transform_test(images).unsqueeze(0)
            outputs = net(images_t.to(device))
            # 取得分最高的那个类 (outputs.data的索引号)
            _, predicted = torch.max(outputs.data, 1)
            print(classes[predicted.item()])  # 打印图片分类结果
            cv2.imshow("test", cv2.cvtColor(numpy.asarray(images), cv2.COLOR_RGB2BGR))  # 显示当前测试的图片内容
            cv2.waitKey()
```

---

## 数据集说明

```
data
├── 阿
│   └── 1.jpg
│   └── 2.jpg
│   └── 3.jpg
│   └── ...
│   └── 99.jpg
├── 你
│   └── 1.jpg
│   └── 2.jpg
│   └── 3.jpg
│   └── ...
│   └── 99.jpg
├── 我
│   └── 1.jpg
│   └── 2.jpg
│   └── 3.jpg
│   └── ...
│   └── 99.jpg
├── ...
│
└── 在
    └── 1.jpg
    └── 2.jpg
    └── 3.jpg
    └── ...
    └── 99.jpg
```

本项目提供网络公开的易盾单文子数据集（链接：https://pan.baidu.com/s/1wl45A1ikrd8qQ9cs4AoKjQ  提取码：oqzv）

---

## 统一生命周期语义与 barrier 迁移计划

`pre_profiling/semantic_export.py` 可在一次完整训练步骤中记录 CNN 或 Transformer 的向量使用、模块执行顺序和 NPU Event 时间，生成 TeraIO 风格的 `semantics.in`：

```python
from pre_profiling.semantic_export import profile_and_export

loss, paths = profile_and_export(
    model, inputs, "data_my_model",
    rank=0, world_size=1, iteration=0, microbatch=0,
)
```

每个 rank 独立输出 `semantics.in` 和 `semantics.meta.json`。将语义文件路径写入 OfflineReducer 配置的 `semantics_input_file`，即可复用现有离线生命周期与 L0/L1/L2 调度。离线结果新增 `migration_plan.txt`，其数值行包含 `barrier_end_time`；在训练配置中将 `train.prefetch_config` 指向该文件即可启用。

运行时由 `InMigrationInfo` 合并重复迁移并跟踪 event/future，消费者前执行 barrier；计划缺少预取 launch 时通过 `ensure_on_device()` 按需恢复。旧 `prefetch.config` 仍受支持。协议、限制与完整示例见 [`../OfflineReducer/docs/SEMANTICS_AND_MIGRATION_PLAN.md`](../OfflineReducer/docs/SEMANTICS_AND_MIGRATION_PLAN.md)。

---

## BERT 迁移实验

`tests/bert_migration_benchmark.py` 使用 HuggingFace 本地随机初始化的 BERT 和合成 token，支持完整 `profile → offline → run` 流程，无需下载模型或数据集。`tests/run_bert_study.py` 负责批量执行，`tests/plot_bert_results.py` 生成 PDF/PNG 图、CSV、Markdown 和 LaTeX 表格。

```bash
source /home/user8/Ascend/ascend-toolkit/set_env.sh
/usr/bin/python tests/run_bert_study.py \
  --base /home/user8/FusionStor/test_results_large/BertBase_b128_s512_g58 \
  --batch-size 128 --seq-len 512 --batches 20 --device 2 \
  --policies baseline AscendHook UNLIMITED L2 \
  --policy-target 40 --l2-targets 28 32 36 40 44 \
  --sync-mode --sync-release

/usr/bin/python tests/plot_bert_results.py \
  --base /home/user8/FusionStor/test_results_large/BertBase_b128_s512_g58 \
  --main-l2-target 40
```

异步实验复用相同安全计划，不传同步开关，并可用 `--compare-base` 直接生成同步/异步对比图：

```bash
/usr/bin/python tests/run_bert_study.py \
  --base /home/user8/FusionStor/test_results_large/BertBase_b128_s512_g58_async \
  --batch-size 128 --seq-len 512 --batches 20 --device 2 \
  --policies baseline AscendHook UNLIMITED L2 \
  --policy-target 40 --l2-targets 28 32 36 40 44

/usr/bin/python tests/plot_bert_results.py \
  --base /home/user8/FusionStor/test_results_large/BertBase_b128_s512_g58_async \
  --main-l2-target 44 \
  --compare-base /home/user8/FusionStor/test_results_large/BertBase_b128_s512_g58
```

若希望在保留异步性能的同时压低 VMM Reserved，启用首次 H2D 前的 D2H 完成屏障和 Reserved 阈值回收。当前推荐 Q/K/V + cache28 路径：Q/K/V 的 D2H 延后到 attention.output.dense 前向完成后，H2D barrier 位于该模块反向之前一个 hook，避免函数式 SDPA 读到空 storage。

```bash
/usr/bin/python tests/run_bert_study.py \
  --base /home/user8/FusionStor/test_results_large/BertBase_b128_s512_g58_async_attention_cache28 \
  --batch-size 128 --seq-len 512 --batches 20 --device 2 \
  --policies baseline AscendHook UNLIMITED L2 \
  --policy-target 40 --l2-targets 28 36 40 44 \
  --drain-d2h-before-h2d --reserved-cache-target-gb 28
```

先用 `--smoke --policies baseline L2` 可执行小模型三批次冒烟测试。实验图和原始 JSONL 均保存在 `--base` 指定目录。同步和异步正式结果均与基线逐步 loss 一致。当前 Q/K/V + cache28 方案中，L0 为 1213.432ms/38788MiB，L2 target=44GB 为 1553.403ms/38212MiB；全同步 L1 仍保持最低显存。Q/K/V 采用上述安全时序，attention.output.dense 因残差路径仍不迁移，其余 FFN 候选保持不变。

---

## 项目声明

本项目提供一种基于残差神经网络进行图像分类的技术实战。项目仅供与个人研究，请勿进行商业操作或攻击网站。
