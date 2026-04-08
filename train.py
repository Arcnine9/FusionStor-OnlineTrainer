#!/usr/bin/env python
# -*- encoding: utf-8 -*-

import os
import signal
import sys
import argparse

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
# 命令行参数
# =========================
parser = argparse.ArgumentParser(description='FusionStore Online Trainer')
parser.add_argument('--debug', action='store_true', 
                    help='启用调试模式（同步等待，详细日志）')
parser.add_argument('--config', type=str, default='./config.yaml',
                    help='配置文件路径')
args = parser.parse_args()

# =========================
# 加载配置
# =========================
with open(args.config, 'r', encoding='utf-8') as f_config:
    config = yaml.load(f_config.read(), Loader=yaml.FullLoader)

# =========================
# 显式设置 device 并确保上下文正确
# =========================
if torch.npu.is_available():
    device_id = config.get("device_id", 5)
    torch.npu.set_device(device_id)
    device = torch.device(f"npu:{device_id}")
else:
    device = torch.device("cpu")

print(f"[INIT] Using device: {device}")
print(f"[INIT] Debug mode: {args.debug}")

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
elif config["net"] == "InceptionV3":
    net = inception_v3(aux_logits=False, init_weights=True)
    from swap_manager import module_transfer
    net = module_transfer.replace_functional(net, verbose=False)
else:
    raise Exception("Unknown network")

net = net.to(device)

# ================= Swap / Hook =================
from swap_manager import SwapManager, HookManager, HookManagerDebug

enable_vector_transfer = config["train"].get("enable_vector_transfer", True)
hook_verbose = config["train"].get("hook_verbose", False) or args.debug

if enable_vector_transfer:
    # 创建 SwapManager
    swap_manager = SwapManager(
        device=device.index,
        buffer_count=config["train"].get("buffer_count", 64),
        enable_logging=hook_verbose
    )
    
    # 根据是否 debug 选择 HookManager 类型
    HookManagerClass = HookManagerDebug if args.debug else HookManager
    
    hook_manager = HookManagerClass(
        swap_manager,
        "prefetch.config",
        net,
        debug=args.debug,
        verbose=hook_verbose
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


criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=0.1)


# ================= Training =================
if __name__ == "__main__":
    print("Start Training:", config["net"])

    for epoch in range(config["train"]["pre_epoch"], config["train"]["epoch"]):
        print(f"\nEpoch: {epoch + 1}")
        net.train()

        for i, (inputs, labels) in enumerate(trainloader):

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = net(inputs)
            loss = criterion(outputs, labels)
            print(f"[DEBUG] Epoch {epoch+1}, Iter {i+1}/{len(trainloader)}, Loss: {loss.item():.4f}")
            loss.backward()
            
            # ★ 梯度裁剪：防止偶发梯度爆炸
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=10.0)
            
            optimizer.step()

            # 每个 batch 结束后清理 swap 状态
            if swap_manager is not None:
                with torch.npu.device(device.index):
                    swap_manager.clear()
                    torch_npu.npu.synchronize()
            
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
            for images, labels in testloader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = net(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = 100. * correct / total
        print(f"Test Acc: {acc:.3f}%")

        torch.save(
            net.state_dict(),
            f"{config['train']['out_model_path']}/net_{epoch+1}_{acc:.3f}.pth"
        )

    # 清理 hook
    if hook_manager is not None:
        hook_manager.remove_hooks()
    
    print("Training Finished")
