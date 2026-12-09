#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import os
import signal
import sys
import argparse
import json

# os.environ['PYTORCH_NPU_ALLOC_CONF'] = 'max_split_size_mb:1024'


# =========================
# 信号处理：确保 Ctrl+C 能终止程序
# =========================
def signal_handler(signum, frame):
    print(f"\n[Signal] 捕获信号 {signum}，正在清理并退出...")
    try:
        import torch_npu
        torch_npu.npu.synchronize()
        torch_npu.npu.empty_cache()
    except:
        pass
    sys.exit(1)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

import PIL
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms
from torchvision.models import resnet as ResNet
from torchvision.models import inception_v3
from torch.utils.data import DataLoader, Dataset
import yaml

import torch_npu

# =========================
# 显存分析工具
# =========================
from mem_profiler import BatchMemProfiler, GlobalMemTracker


# =========================
# 命令行参数
# =========================
parser = argparse.ArgumentParser(description='FusionStore Online Trainer')
parser.add_argument('--debug', action='store_true', 
                    help='启用调试模式（同步等待，详细日志）')
parser.add_argument('--sync-mode', action='store_true',
                    help='启用完全同步迁移模式（launch_d2h/h2d 后立即阻塞，不依赖事件同步）')
parser.add_argument('--config', type=str, default='./config.yaml',
                    help='配置文件路径')
parser.add_argument('--mem-profile', action='store_true',
                    help='启用 batch 级显存分析（输出到 mem_trace.jsonl）')
parser.add_argument('--pre-profiling', action='store_true', default=False,
                    help='启用预分析（pre-profiling）：训练前对各层前向/反向时间进行采样，生成 hook_profiling.txt')
parser.add_argument('--pre-profiling-config', type=str, default='pre_profiling/layers.config',
                    help='pre-profiling 使用的 layers.config 路径（默认: pre_profiling/layers.config）')
parser.add_argument('--pre-profiling-runs', type=int, default=5,
                    help='pre-profiling 正式测量次数（默认: 5）')
parser.add_argument('--pre-profiling-warmup', type=int, default=2,
                    help='pre-profiling 预热次数（默认: 2）')
args = parser.parse_args()

# =========================
# 加载配置
# =========================
with open(args.config, 'r', encoding='utf-8') as f_config:
    config = yaml.load(f_config.read(), Loader=yaml.FullLoader)

# =========================
# VMM allocator（可选，通过 config 配置）
# 必须在任何 NPU 初始化（set_device/分配）之前装入，否则 torch_npu 拒绝换 allocator
# =========================
if torch.npu.is_available() and config["train"].get("vmm_allocator", False):
    from swap_manager.vmm_allocator import install_vmm_allocator
    install_vmm_allocator()

# =========================
# 显式设置 device 并确保上下文正确
# =========================
if torch.npu.is_available():
    device_id = config.get("device_id", 0)
    torch.npu.set_device(device_id)
    device = torch.device(f"npu:{device_id}")
else:
    device = torch.device("cpu")

print(f"[INIT] Using device: {device}")
print(f"[INIT] Debug mode: {args.debug}")

# =========================
# 显存硬限制（可选，通过 config 配置）
# =========================
if torch.npu.is_available():
    target_memory_fraction = config["train"].get("memory_fraction")
    if target_memory_fraction is not None:
        torch_npu.npu.set_per_process_memory_fraction(target_memory_fraction, device=device_id)
        print(f"[HARD LIMIT] NPU memory fraction set to {target_memory_fraction:.4f} (~{64*target_memory_fraction:.1f}GB/64GB)")
    else:
        print("[HARD LIMIT] 未配置 memory_fraction，不设置显存上限")

if not os.path.exists(config["train"]["out_model_path"]):
    raise Exception("模型保存路径不存在")


# ================= Dataset =================
class CNNNetworkDataset(Dataset):
    def __init__(self, base_dataset, transform=None, should_invert=True):
        self.base_dataset = base_dataset
        self.transform = transform
        self.should_invert = should_invert

    def __getitem__(self, index):
        img, label = self.base_dataset[index]
        if self.should_invert:
            img = PIL.ImageOps.invert(img)
        if self.transform:
            img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.base_dataset)


transform_train = transforms.Compose([
    transforms.Resize((config["width"], config["height"])),
    transforms.RandomHorizontalFlip(0.5 if config["train"]["rotating"] else 0),
    transforms.ToTensor(),
])

transform_test = transforms.Compose([
    transforms.Resize((config["width"], config["height"])),
    transforms.ToTensor(),
])

train_dataset = torchvision.datasets.CIFAR10(
    root=config["train"]["train_data"],
    train=True,
    download=True,
    transform=transform_train
)

test_dataset = torchvision.datasets.CIFAR10(
    root=config["train"]["test_data"],
    train=False,
    download=True,
    transform=transform_test
)

trainloader = DataLoader(
    train_dataset,
    batch_size=config["train"]["batch_size"],
    shuffle=True,
    num_workers=config["train"]["num_workers"]
)

testloader = DataLoader(
    test_dataset,
    batch_size=config["train"]["batch_size"],
    shuffle=True,
    num_workers=config["train"]["num_workers"]
)

classes = train_dataset.classes


# ================= Model =================
if config["net"] == "ResNet18":
    net = ResNet.resnet18(num_classes=len(classes))
elif config["net"] == "ResNet34":
    net = ResNet.resnet34(num_classes=len(classes))
elif config["net"] == "ResNet50":
    net = ResNet.resnet50(num_classes=len(classes))
elif config["net"] == "ResNet101":
    net = ResNet.resnet101(num_classes=len(classes))
elif config["net"] == "ResNet152":
    net = ResNet.resnet152(num_classes=len(classes))
    from swap_manager import module_transfer
    net = module_transfer.replace_functional(net, verbose=False)
elif config["net"] == "InceptionV3":
    net = inception_v3(aux_logits=False, init_weights=True)
    from swap_manager import module_transfer
    net = module_transfer.replace_functional(net, verbose=False)
else:
    raise Exception("Unknown network")

net = net.to(device)


# ================= Pre-Profiling =================
if args.pre_profiling:
    print(f"\n{'='*60}")
    print("[PRE-PROFILING] 启动预分析模式")
    print(f"[PRE-PROFILING] 配置文件: {args.pre_profiling_config}")
    print(f"[PRE-PROFILING] 测量次数: runs={args.pre_profiling_runs}, warmup={args.pre_profiling_warmup}")
    print(f"{'='*60}")
    
    # 延迟导入，确保未开启 --pre-profiling 时代码路径完全一致
    from pre_profiling.pre_profiling_v2 import run_pre_profiling
    
    run_pre_profiling(
        model=net,
        layer_config_path=args.pre_profiling_config,
        output_path='pre_profiling/module_profiling.txt',
        hook_output_path='pre_profiling/hook_profiling.txt',
        device_id=device.index if torch.npu.is_available() else 0,
        num_runs=args.pre_profiling_runs,
        warmup=args.pre_profiling_warmup,
        verbose=args.debug
    )
    
    print(f"\n{'='*60}")
    print("[PRE-PROFILING] 预分析完成，继续训练流程")
    print(f"{'='*60}\n")


# ================= Swap / Hook =================
from swap_manager import SwapManager, HookManager, HookManagerDebug
from swap_manager.oom_guard import run_with_oom_retry

enable_vector_transfer = config["train"].get("enable_vector_transfer", True)
hook_verbose = config["train"].get("hook_verbose", False) or args.debug
# lazy_release 机制已停用：实验证明延迟释放池在显存硬帽下会顶破峰值（见 AGENTS.md §5.5）。
# 相关代码保留在 swapManager.py / hook.py / oom_guard.py 中以便后续参考，此处硬编码关闭。
# lazy_release = config["train"].get("lazy_release", False)
# oom_retry = config["train"].get("oom_retry", 3)
# oom_empty_cache = config["train"].get("oom_empty_cache", False)
# oom_flush_all = config["train"].get("oom_flush_all", False)
lazy_release = False
oom_retry = 3
oom_empty_cache = False
oom_flush_all = False

if enable_vector_transfer:
    # 创建 SwapManager
    swap_manager = SwapManager(
        device=device.index,
        buffer_count=config["train"].get("buffer_count", 64),
        enable_logging=hook_verbose,
        lazy_release=lazy_release,
        parallel_streams=config["train"].get("parallel_transfer_streams", False),
        cache_host_buffers=config["train"].get("cache_host_buffers", True),
        host_cache_gb=config["train"].get("host_cache_gb", 8.0),
        async_release=config["train"].get("async_release", True),
        empty_cache_on_clear=config["train"].get("empty_cache_per_batch", False)
    )
    
    # 根据是否 debug 选择 HookManager 类型
    HookManagerClass = HookManagerDebug if args.debug else HookManager
    
    prefetch_config_path = config["train"].get("prefetch_config", "prefetch.config")
    
    hook_manager = HookManagerClass(
        swap_manager,
        prefetch_config_path,
        net,
        debug=args.debug,
        verbose=hook_verbose,
        sync_mode=args.sync_mode,
        probe_input_shape=(2, 3, config["height"], config["width"])
    )
    
    # 设置 hooks
    hook_manager.setup()
    
    # 清理临时变量
    torch_npu.npu.empty_cache()
    
    print(f"向量迁移功能已启用 (enable_vector_transfer={enable_vector_transfer}, device={device})")
    print(f"HookManager: {HookManagerClass.__name__}")
    print(f"[MEMORY] 显存释放监控：立即释放模式，异步确认 + 强制同步点")
else:
    swap_manager = None
    hook_manager = None
    print(f"向量迁移功能已禁用 (enable_vector_transfer={enable_vector_transfer})")

# ================= 显存分析器初始化 =================
mem_profiler = None
global_mem_tracker = None
if args.mem_profile:
    mem_profiler = BatchMemProfiler(device=device.index, log_file="mem_trace.jsonl")
    global_mem_tracker = GlobalMemTracker(device=device.index, print_interval=50)
    mem_profiler.enable()
    print(f"[MEM-PROF] Batch 级显存分析已启用，日志: mem_trace.jsonl")

# 可选逐步指标：用于 L0/L1/L2 的同阈值性能对照，不影响默认训练路径。
step_metrics_path = config["train"].get("step_metrics_path")
step_metrics_enabled = bool(step_metrics_path) and torch.npu.is_available()
if step_metrics_enabled:
    with open(step_metrics_path, "w", encoding="utf-8"):
        pass
    print(f"[STEP-METRICS] Writing JSONL to {step_metrics_path}")
max_train_batches = config["train"].get("max_train_batches")
max_test_batches = config["train"].get("max_test_batches")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)


# ================= Training =================
if __name__ == "__main__":
    print("Start Training:", config["net"])

    for epoch in range(config["train"]["pre_epoch"], config["train"]["epoch"]):
        print(f"\nEpoch: {epoch + 1}")
        net.train()

        for i, (inputs, labels) in enumerate(trainloader):
            if max_train_batches is not None and i >= max_train_batches:
                break
            # ★ 显存分析：batch 开始
            if mem_profiler is not None:
                mem_profiler.start_batch()

            inputs = inputs.to(device)
            labels = labels.to(device)
            if step_metrics_enabled:
                torch.npu.reset_peak_memory_stats(device)
                step_start_event = torch.npu.Event(enable_timing=True)
                step_forward_event = torch.npu.Event(enable_timing=True)
                step_backward_event = torch.npu.Event(enable_timing=True)
                step_end_event = torch.npu.Event(enable_timing=True)
                step_start_event.record()

            def train_core_step():
                """一个 batch 的核心训练步骤，用于 OOM 重试保护"""
                optimizer.zero_grad()
                
                # ★ 显存采样：zero_grad 后（baseline）
                if mem_profiler is not None:
                    mem_profiler.record("zero_grad", swap_manager)

                outputs_local = net(inputs)
                
                # ★ 显存采样：forward 完成（理论峰值）
                if mem_profiler is not None:
                    mem_profiler.record("fwd_peak", swap_manager)
                
                loss_local = criterion(outputs_local, labels)
                if step_metrics_enabled:
                    step_forward_event.record()

                # ★ 显存采样：forward 后（D2H 已启动）
                if mem_profiler is not None:
                    mem_profiler.record("fwd_post", swap_manager)

                loss_local.backward()
                if step_metrics_enabled:
                    step_backward_event.record()
                
                # ★ 显存采样：backward 完成（H2D 已恢复）
                if mem_profiler is not None:
                    mem_profiler.record("bwd_peak", swap_manager)
                
                # ★ 梯度裁剪：防止偶发梯度爆炸
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=10.0)
                
                optimizer.step()
                
                return outputs_local, loss_local

            # 启用 lazy_release 时，用 OOM guard 包裹核心步骤
            use_oom_guard = (lazy_release and oom_retry > 0 and swap_manager is not None)
            if use_oom_guard:
                outputs, loss = run_with_oom_retry(
                    train_core_step, swap_manager, max_retries=oom_retry,
                    empty_cache_after_release=oom_empty_cache,
                    flush_all_on_oom=oom_flush_all,
                )
            else:
                outputs, loss = train_core_step()
            if step_metrics_enabled:
                step_end_event.record()

            print(f"[DEBUG] Epoch {epoch+1}, Iter {i+1}/{len(trainloader)}, Loss: {loss.item():.4f}")

            # 每个 batch 结束后清理 swap 状态
            if swap_manager is not None:
                with torch.npu.device(device.index):
                    swap_manager.clear()
                    torch_npu.npu.synchronize()

            if step_metrics_enabled:
                torch_npu.npu.synchronize()
                mem_stats = torch.npu.memory_stats(device)
                metric = {
                    "epoch": epoch + 1,
                    "iteration": i + 1,
                    "step_time_ms": step_start_event.elapsed_time(step_end_event),
                    "forward_time_ms": step_start_event.elapsed_time(step_forward_event),
                    "backward_time_ms": step_forward_event.elapsed_time(step_backward_event),
                    "loss": loss.item(),
                    "peak_allocated_mb": mem_stats["allocated_bytes.all.peak"] / 1024**2,
                    "peak_reserved_mb": mem_stats["reserved_bytes.all.peak"] / 1024**2,
                    "swap_stats": swap_manager.get_stats() if swap_manager is not None else {},
                }
                with open(step_metrics_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(metric) + "\n")
                print(f"[STEP-METRIC] iter={i+1} time_ms={metric['step_time_ms']:.3f} "
                      f"peak_reserved_mb={metric['peak_reserved_mb']:.1f}")

            # ★ 显存采样：batch 结束（clear 后）
            if mem_profiler is not None:
                mem_profiler.end_batch(swap_manager)
                summary = mem_profiler.get_summary()
                if summary and i % 50 == 0:
                    print(f"\n[MEM-PROF] Iter {i+1}: Peak={summary['peak_mb']:.1f}MB, "
                          f"Delta={summary['delta_mb']:.1f}MB, "
                          f"Phases={summary['phases']}")
                if global_mem_tracker is not None:
                    global_mem_tracker.record_batch_peak(summary.get('peak_mb', 0))
                    global_mem_tracker.print_stats(i+1)
            
            _, predicted = torch.max(outputs.data, 1)
            acc = (predicted == labels).float().mean() * 100
            print(
                f"[epoch:{epoch+1}, iter:{i+1}/{len(trainloader)}] "
                f"Loss: {loss.item():.4f} | Acc: {acc:.2f}%"
            )

        # ===== test =====
        net.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for test_i, (images, labels) in enumerate(testloader):
                if max_test_batches is not None and test_i >= max_test_batches:
                    break
                images = images.to(device)
                labels = labels.to(device)
                outputs = net(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = 100. * correct / total if total else 0.0
        print(f"Test Acc: {acc:.3f}%")

        if config["train"].get("save_model", True):
            torch.save(
                net.state_dict(),
                f"{config['train']['out_model_path']}/net_{epoch+1}_{acc:.3f}.pth"
            )

    # 清理 hook
    if hook_manager is not None:
        hook_manager.remove_hooks()
    
    print("Training Finished")
