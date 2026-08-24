#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
下载 CIFAR10 训练集/测试集到 /models/DNN_data，并补齐 train.py 运行所需的
目录结构和 classes.txt。

用法:
    sudo /usr/bin/python download_cifar10_to_models.py

说明:
    - 必须使用 /usr/bin/python（系统 Python 3.9），torch/torchvision 安装在该环境。
    - /models/DNN_data 当前为 root 所有，首次运行需要 sudo；后续可直接运行。
"""

import os

ROOT = "/models/DNN_data"

# train.py 会通过 os.path.exists 检查模型保存目录，必须提前创建
os.makedirs(os.path.join(ROOT, "model"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "prof"), exist_ok=True)

import torchvision

# 下载训练集与测试集；torchvision 会放到 ROOT/cifar-10-batches-py/
train_set = torchvision.datasets.CIFAR10(
    root=ROOT, train=True, download=True
)
test_set = torchvision.datasets.CIFAR10(
    root=ROOT, train=False, download=True
)

# 生成 classes.txt，与 test.py 中读取 class_path 的逻辑保持一致
classes_path = os.path.join(ROOT, "classes.txt")
with open(classes_path, "w", encoding="utf-8") as f:
    for cls in train_set.classes:
        f.write(cls + "\n")

print(f"[OK] CIFAR10 已下载到: {ROOT}")
print(f"[OK] 类别文件已写入: {classes_path}")
print(f"[OK] 类别数: {len(train_set.classes)}")
print("     classes:", ", ".join(train_set.classes))
