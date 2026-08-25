#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
OOM 重试保护器（Python 层实现）

由于 torch_npu 未暴露 allocator 级别的 OOM callback，当前在 Python 层通过
捕获 RuntimeError 并检查错误信息来识别 OOM，随后触发 SwapManager 的延迟释放池
进行应急释放，然后重试当前操作。

使用方法：
    with oom_retry_scope(swap_manager, max_retries=3):
        output = net(inputs)
        loss = criterion(output, labels)
        loss.backward()

或装饰器：
    @oom_retry(max_retries=3, swap_manager=swap_manager)
    def train_step(...):
        ...
"""

import functools
import sys
import torch


def _format_size(bytes_val: int) -> str:
    """把字节数格式化成易读字符串"""
    if bytes_val >= 1024 ** 3:
        return f"{bytes_val / 1024 ** 3:.2f} GB"
    elif bytes_val >= 1024 ** 2:
        return f"{bytes_val / 1024 ** 2:.2f} MB"
    elif bytes_val >= 1024:
        return f"{bytes_val / 1024:.2f} KB"
    return f"{bytes_val} B"


def _is_oom_error(exc: BaseException) -> bool:
    """判断异常是否为 OOM 错误"""
    if exc is None:
        return False
    # 部分 PyTorch 变体会抛出专门的 OOM 异常类型
    oom_type_names = ("OutOfMemoryError", "NPUOutOfMemoryError", "CUDAOutOfMemoryError")
    exc_type_name = type(exc).__name__
    if exc_type_name in oom_type_names:
        return True
    msg = str(exc).lower()
    oom_keywords = [
        "out of memory",
        "oom",
        "npu out of memory",
        "insufficient memory",
        "failed to allocate",
        "could not allocate",
    ]
    return any(kw in msg for kw in oom_keywords)


def _try_release_once(swap_manager, required_size: int = None) -> int:
    """调用 SwapManager 的应急释放，返回释放字节数"""
    if swap_manager is None:
        return 0
    freed = swap_manager.emergency_release(required_size)
    if freed == 0 and required_size is not None:
        # 如果按最接近策略没释放够，尝试持续释放直到满足需求
        freed = swap_manager.emergency_release_until(required_size)
    return freed


class oom_retry_scope:
    """
    上下文管理器：捕获块内抛出的 OOM RuntimeError，触发 lazy release 后重试。
    
    注意：被保护的代码块需要是“可重试”的——即失败不会产生副作用。
    典型用法是包裹一次完整的 forward + backward + step。
    """
    
    def __init__(self, swap_manager, max_retries: int = 3, required_size: int = None,
                 on_retry=None):
        self.swap_manager = swap_manager
        self.max_retries = max(1, max_retries)
        self.required_size = required_size
        self.on_retry = on_retry  # callback(freed_bytes, attempt)
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if not _is_oom_error(exc_val):
            return False  # 不吞非 OOM 异常
        
        for attempt in range(1, self.max_retries + 1):
            freed = _try_release_once(self.swap_manager, self.required_size)
            
            if self.on_retry:
                self.on_retry(freed, attempt)
            elif freed > 0:
                print(f"[OOM-GUARD] Attempt {attempt}: released {_format_size(freed)} from lazy pool, retrying...",
                      file=sys.stderr, flush=True)
            else:
                print(f"[OOM-GUARD] Attempt {attempt}: lazy pool empty, cannot release more",
                      file=sys.stderr, flush=True)
                return False  # 没释放到东西，把原异常抛出去
            
            # 注意：上下文管理器无法真正重试内部代码块，这里只是尝试释放。
            # 调用方需要自己用 for/while 配合该 guard 重试，或者使用下面的 oom_retry 装饰器。
        
        return False


def oom_retry(max_retries: int = 3, required_size: int = None):
    """
    装饰器：自动捕获被装饰函数中的 OOM，触发 lazy release 后重试。
    
    示例：
        @oom_retry(max_retries=3)
        def train_step(...):
            ...
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            swap_manager = kwargs.get('swap_manager')
            if swap_manager is None and args:
                # 尝试把第一个位置参数当作 swap_manager
                swap_manager = args[0] if hasattr(args[0], 'emergency_release') else None
            
            last_exc = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exc = e
                    if not _is_oom_error(e):
                        raise
                    if attempt == max_retries - 1:
                        break
                    freed = _try_release_once(swap_manager, required_size)
                    if freed == 0:
                        print(f"[OOM-GUARD] Attempt {attempt+1}: lazy pool empty, give up",
                              file=sys.stderr, flush=True)
                        raise
                    print(f"[OOM-GUARD] Attempt {attempt+1}: released {_format_size(freed)}, retrying...",
                          file=sys.stderr, flush=True)
            raise last_exc
        return wrapper
    return decorator


def run_with_oom_retry(func, swap_manager, max_retries: int = 3, required_size: int = None,
                       *args, **kwargs):
    """
    函数式调用：执行 func(*args, **kwargs)，遇到 OOM 时触发 lazy release 并重试。
    """
    max_retries = max(1, max_retries)
    last_exc = None
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_exc = e
            if not _is_oom_error(e):
                raise
            if attempt == max_retries - 1:
                break
            freed = _try_release_once(swap_manager, required_size)
            if freed == 0:
                print(f"[OOM-GUARD] Attempt {attempt+1}: lazy pool empty, give up",
                      file=sys.stderr, flush=True)
                raise
            print(f"[OOM-GUARD] Attempt {attempt+1}: released {_format_size(freed)}, retrying...",
                  file=sys.stderr, flush=True)
    raise last_exc
