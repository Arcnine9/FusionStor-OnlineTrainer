# Pre-Profiling Module (v2)

神经网络模块预分析工具，用于测量各层前向/反向传播时间，生成供 C++ 离线分析器使用的 `hook_profiling.txt`。

## 核心功能

1. **自动解析 `layers.config`**: 从 OfflineReducer 输出提取 shape 和连接信息
2. **精确时间测量**: 支持 warmup、多次测量、标准差计算
3. **多设备支持**: NPU (Ascend)
4. **双向测量**: 分别测量前向和反向传播时间
5. **灵活输出**: 详细文本 + 精简 Hook 格式
6. **Inplace ReLU 兼容**: 探测阶段仅使用 forward hook，避免 ResNet 大量 `inplace=True` ReLU 冲突
7. **多输入模块支持**: 自动适配 FX 转换后的 `Add` / `Cat` 层

## 前置条件

1. **生成 `layers.config`**
   在 `OfflineReducer/src` 目录下运行纯分析模式：
   ```bash
   ./gpg configs/ResNet.config < ../data/ResNet/model_info_ResNet152.txt
   ```
   生成的 `layers_end.config`（hook_id 正确）会位于：
   ```
   ../results/ResNet152/Ascend/statistics/layers_end.config
   ```
   将其复制到本目录并重命名为 `layers.config`：
   ```bash
   cp ../results/ResNet152/Ascend/statistics/layers_end.config ./layers.config
   ```
   > ⚠️ **注意**：必须使用 `layers_end.config`（或 `layers.config` 在 `init_hook_nodes` 之后打印的版本），因为 `layers.config` 早期打印时 hook_id 全为 0，会导致解析失败。

2. **确认 NPU 环境**
   ```bash
   npu-smi info
   ```

## 使用方式

### 方式一：通过 train.py 启动（推荐）

在训练前自动完成预采样，复用训练流程中已经 FX 转换的模型：

```bash
python train.py --config ResNet_config.yaml \
    --pre-profiling \
    --pre-profiling-config pre_profiling/layers.config \
    --pre-profiling-runs 5 \
    --pre-profiling-warmup 2
```

参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--pre-profiling` | `False` | 是否启用预分析 |
| `--pre-profiling-config` | `pre_profiling/layers.config` | `layers.config` 文件路径 |
| `--pre-profiling-runs` | `5` | 正式测量次数 |
| `--pre-profiling-warmup` | `2` | 预热次数 |

> 不加 `--pre-profiling` 时，训练流程与移植前完全一致，零侵入。

### 方式二：独立运行 pre_profiling_v2.py

**ResNet152（完整精度，较慢）**
```bash
python pre_profiling_v2.py layers.config \
    --model resnet152 \
    --device 7 \
    --runs 5 \
    --warmup 2 \
    --output module_profiling.txt \
    --hook-output hook_profiling.txt
```

**ResNet152（快速验证，推荐测试时使用）**
```bash
python pre_profiling_v2.py layers.config \
    --model resnet152 \
    --device 7 \
    --runs 1 \
    --warmup 1 \
    --output module_profiling.txt \
    --hook-output hook_profiling.txt
```

### 方式三：整模型采样（大 batch 推荐）

`pre_profiling_e2e.py` 在少量完整训练步骤中，通过 pre/post hook 一次性记录全部
模块的 NPU Event，避免逐层创建虚拟输入和数百次同步。输出格式与 v2 完全一致，
并同样支持 `timing_fit.py`：

```bash
python pre_profiling/pre_profiling_e2e.py layers.config \
    --model inception_v3 --device 1 --runs 3 --warmup 1 \
    --output module_profiling.txt --hook-output hook_profiling_raw.txt
```

整模型反向事件的累计值可能包含调度/依赖开销，建议再用
`export_step_reference.py` 导出的真实训练分项时间做一次缩放校准。

### 方式四：Python API

```python
from pre_profiling.pre_profiling_v2 import run_pre_profiling
from torchvision.models import resnet152

model = resnet152(weights=None)

results = run_pre_profiling(
    model=model,
    layer_config_path='./layers.config',
    output_path='module_profiling.txt',
    hook_output_path='hook_profiling.txt',
    device_id=7,
    num_runs=5,
    warmup=2
)
```

## 支持的模型

| 模型 | 命令行参数 |
|------|-----------|
| ResNet18 | `--model resnet18` |
| ResNet34 | `--model resnet34` |
| ResNet50 | `--model resnet50` |
| ResNet101 | `--model resnet101` |
| ResNet152 | `--model resnet152` |
| InceptionV3 | `--model inception_v3` |

## 输出文件

### `hook_profiling.txt`（供 C++ 离线分析使用）
格式：
```
hook_id|fwd_time_us|bwd_time_us|module_name|layer_type
```
示例：
```
1|7613.24|5234.50|conv1|Conv2d
2|3977.97|4123.10|bn1|BatchNorm2d
```

### `module_profiling.txt`（人眼可读）
包含每层的前向/反向时间、标准差、输入/输出 shape、参数量等。

当前版本的计时语义为 `backward_only_event_v2`：前向和反向均使用
`torch.npu.Event`，反向区间只包含 `backward()`，不包含建立 autograd 图的前向、
随机梯度生成或 host 同步。无参数层（ReLU/Pool/Add 等）的反向也会实际测量。

### 时间样本拟合与整步校准

`timing_fit.py` 可对原始样本做 median/MAD 异常值剔除，并可选地用真实训练的
整步 profiler 时间校准各层时间总和：

```bash
python pre_profiling/timing_fit.py \
    --hook-input pre_profiling/hook_profiling.txt \
    --raw-input pre_profiling/module_profiling.txt \
    --reference step_reference.json \
    --output pre_profiling/hook_profiling_fitted.txt
```

`step_reference.json` 示例（两个键均可独立省略）：

```json
{"forward_time_us": 123456.0, "backward_time_us": 234567.0}
```

设置 `train.step_metrics_path` 后，训练指标会包含 forward/backward 分项 Event
时间。可直接从稳态 batch 生成参考文件：

```bash
python pre_profiling/export_step_reference.py \
    --metrics test_results_l2/optimized/AscendHook_release_0.215.jsonl \
    --output step_reference.json \
    --skip-first 1 --iterations 5
```

输出的 `hook_profiling_fitted.txt` 可直接作为 OfflineReducer 的
`hook_profiling_file`，同时生成 `.fit.json` 报告缩放系数和剔除样本数。旧版
`module_profiling.txt` 没有 `backward_only_event_v2` 标记，拟合器会先扣除其中的
前向分量；旧数据仍建议重新采样，因为旧版无参数层反向被错误记为零。

## 注意事项

### 1. FX 转换（Add/ReLU 封装为 Module）

`pre_profiling_v2.py` 启动时会自动调用 `swap_manager.module_transfer.replace_functional` 进行 FX 转换：
- `F.relu` / `torch.relu` → 可 hook 的 `ReLU` Module（避免 inplace 问题）
- `out + identity`（内置 add）→ 可 hook 的 `Add` Module
- `F.max_pool2d` → `MaxPool2d` Module

转换后 ResNet152 的 50 个 Bottleneck 中的 Add 操作都会被封装为独立 `nn.Module`，从而被 `named_modules()` 探测到，实现 **514/514 全部匹配**。

转换统计示例：
```
[FX] 替换完成：Add=50, Cat=0, ReLU=51, MaxPool2d=1, AvgPool2d=0
[Match] 成功: 514/514
```

> ⚠️ 若 FX 转换未生效（如 `[INFO] FX conversion not available`），通常是因为 Python 找不到 `swap_manager` 包。确保从 `OnlineTrainer/` 根目录运行，或 `pre_profiling/` 目录已自动将父目录加入 `sys.path`。

### 2. Inplace ReLU 兼容
原始实现使用 `register_full_backward_hook` 进行反向探测，会与 ResNet 中大量的 `inplace=True` ReLU 冲突导致崩溃。  
**当前实现**：探测阶段仅注册前向 hook，反向时间通过单独测量每个模块的 `backward()` 获得，彻底避免 inplace 冲突。

### 3. 运行时间估算
- `--runs 1 --warmup 1`：约 10-15 分钟（ResNet152，~514 层）
- `--runs 5 --warmup 2`：约 1-2 小时（ResNet152，~514 层）

### 4. Hook ID 必须正确
如果 `layers.config` 中所有层的 `Hook ID` 都是 `0`，`LayerConfigParser` 会将其识别为只有 1 层，导致后续探测输入 shape 错误（如 `(1, 2048, 1, 1)`）。  
**解决方法**：使用 OfflineReducer 在 `init_hook_nodes()` 之后打印的 `layers_end.config`。

### 5. 与 train.py 的协同
通过 `train.py --pre-profiling` 启动时，pre-profiling 复用训练流程中**已经 FX 转换的模型**（`module_transfer.replace_functional` 已执行），因此测量结果与训练时 Hook 系统看到的模块结构完全一致，保证 `hook_profiling.txt` 中的 hook_id 与运行时 Hook 回调一一对应。
