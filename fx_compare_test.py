"""
对比 FX 转换前后的 InceptionV3 行为差异
"""
import torch
import torch.nn as nn
import sys
import os

# 加载当前版本的 module_transfer
from swap_manager import module_transfer as current_mt

# 加载 4407d4f 版本的 module_transfer
sys.path.insert(0, '/tmp')
import importlib.util
spec = importlib.util.spec_from_file_location("old_mt", "/tmp/4407_module_transfer.py")
old_mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old_mt)

from torchvision.models import inception_v3

def count_relu_modules(model, label):
    relu_modules = []
    for n, m in model.named_modules():
        if 'ReLU' in type(m).__name__:
            relu_modules.append((n, type(m).__name__, getattr(m, 'inplace', None)))
    print(f"\n{label}: {len(relu_modules)} ReLU modules")
    for n, t, inp in relu_modules[:10]:
        print(f"  {n}: {t}, inplace={inp}")
    if len(relu_modules) > 10:
        print(f"  ... and {len(relu_modules)-10} more")
    return relu_modules

def compare_models():
    device = 'cpu'
    
    # 创建原始模型
    model_orig = inception_v3(aux_logits=False, init_weights=True)
    model_orig.eval()
    
    # 当前版本 FX 转换
    model_current = current_mt.replace_functional(
        inception_v3(aux_logits=False, init_weights=True), verbose=False
    )
    model_current.eval()
    
    # 4407d4f 版本 FX 转换
    model_old = old_mt.replace_functional(
        inception_v3(aux_logits=False, init_weights=True), verbose=False
    )
    model_old.eval()
    
    print("="*60)
    print("模块数量对比")
    print("="*60)
    print(f"原始模型 modules: {sum(1 for _ in model_orig.named_modules())}")
    print(f"当前 FX 转换 modules: {sum(1 for _ in model_current.named_modules())}")
    print(f"4407d4f FX 转换 modules: {sum(1 for _ in model_old.named_modules())}")
    
    print("\n" + "="*60)
    print("当前版本新增的模块（对比 4407d4f）")
    print("="*60)
    old_names = set(name for name, _ in model_old.named_modules())
    added = []
    for name, mod in model_current.named_modules():
        if name not in old_names:
            added.append((name, type(mod).__name__))
    if added:
        for n, t in added:
            print(f"  + {n}: {t}")
    else:
        print("  (无差异)")
    
    print("\n" + "="*60)
    print("前向输出对比")
    print("="*60)
    x = torch.randn(2, 3, 299, 299)
    
    with torch.no_grad():
        out_orig = model_orig(x)
        out_current = model_current(x)
        out_old = model_old(x)
    
    diff_current = (out_orig - out_current).abs().max().item()
    diff_old = (out_orig - out_old).abs().max().item()
    diff_current_old = (out_current - out_old).abs().max().item()
    
    print(f"原始 vs 当前 FX: max_diff = {diff_current:.6e}")
    print(f"原始 vs 4407d4f: max_diff = {diff_old:.6e}")
    print(f"当前 vs 4407d4f: max_diff = {diff_current_old:.6e}")
    
    print("\n" + "="*60)
    print("ReLU 模块详情对比")
    print("="*60)
    count_relu_modules(model_orig, "原始")
    count_relu_modules(model_old, "4407d4f")
    count_relu_modules(model_current, "当前")

    print("\n" + "="*60)
    print("Backward 对比（单模型，小batch）")
    print("="*60)
    
    x_small = torch.randn(1, 3, 299, 299)
    for model, label in [(model_orig, "原始"), (model_current, "当前FX"), (model_old, "4407d4f")]:
        model.train()
        m = model
        x_grad = x_small.clone().requires_grad_(True)
        out = m(x_grad)
        loss = out.sum()
        try:
            loss.backward()
            grad_norm = x_grad.grad.norm().item() if x_grad.grad is not None else 0
            print(f"{label}: backward OK, input grad norm = {grad_norm:.6f}")
        except Exception as e:
            print(f"{label}: backward FAILED: {type(e).__name__}: {e}")

if __name__ == "__main__":
    compare_models()
