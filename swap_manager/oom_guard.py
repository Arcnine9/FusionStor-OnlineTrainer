#!/usr/bin/env python3
# -*- encoding: utf-8 -*-
"""
OOM 重试保护器（Python 层实现）

由于 torch_npu 未暴露 allocator 级别的 OOM callback，当前在 Python 层通过
捕获 RuntimeError 并检查错误信息来识别 OOM，随后触发 SwapManager 的延迟释放池
进行应急释放，然后重试当前操作。

增强日志目标：
1. 在 OOM 瞬间打印 NPU 显存快照（allocated / reserved / active / inactive）。
2. 尽可能从 OOM 报错中解析本次申请的字节数。
3. 打印应急释放选中的 tensor（id、size、state）。
4. 释放后再次打印显存快照，帮助判断：
   - 碎片：reserved 高、inactive 高，但申请仍失败；
   - 被重占：reserved 没降，allocated 很快涨回；
   - 总量不足：reserved + 剩余设备空闲 < 申请量。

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
import re
import sys
import torch


def _format_size(bytes_val: int) -> str:
    """把字节数格式化成易读字符串"""
    if bytes_val is None:
        return "N/A"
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


def _parse_oom_request_size(exc: BaseException) -> int:
    """从 OOM 报错中解析尝试分配的字节数，解析失败返回 None。
    同时支持 GB/MB/KB/B 与 GiB/MiB/KiB/Bi 写法。
    """
    if exc is None:
        return None
    msg = str(exc)
    patterns = [
        r"tried\s+to\s+allocate\s+([\d.]+)\s*([tgmkb]i?b)(?:\s*[\(\[;,]|\s*$)",
        r"allocate\s+([\d.]+)\s*([tgmkb]i?b)(?:\s*[\(\[;,]|\s*$)",
        r"allocation\s+of\s+([\d.]+)\s*([tgmkb]i?b)",
        r"requested\s+([\d.]+)\s*([tgmkb]i?b)",
    ]
    mult = {
        'b': 1,
        'kb': 1024,
        'mb': 1024 ** 2,
        'gb': 1024 ** 3,
        'tb': 1024 ** 4,
        'kib': 1024,
        'mib': 1024 ** 2,
        'gib': 1024 ** 3,
        'tib': 1024 ** 4,
    }
    for pat in patterns:
        m = re.search(pat, msg, re.IGNORECASE)
        if m:
            try:
                return int(float(m.group(1)) * mult[m.group(2).lower()])
            except (ValueError, KeyError):
                continue
    return None


def _get_npu_mem_snapshot(device: int) -> dict:
    """获取 NPU 显存快照（字节），torch_npu 不可用时返回空 dict"""
    try:
        import torch_npu
        stats = torch_npu.npu.memory_stats_as_nested_dict(device)
        return {
            'allocated': stats['allocated_bytes']['all']['current'],
            'reserved': stats['reserved_bytes']['all']['current'],
            'active': stats['active_bytes']['all']['current'],
            'inactive': stats['inactive_split_bytes']['all']['current'],
            'num_alloc_retries': stats.get('num_alloc_retries', 0),
            'num_ooms': stats.get('num_ooms', 0),
        }
    except Exception:
        return {}


def _log_mem_state(prefix: str, device: int):
    """打印显存快照"""
    snap = _get_npu_mem_snapshot(device)
    if not snap:
        return
    print(
        f"[OOM-GUARD] {prefix}: "
        f"allocated={_format_size(snap['allocated'])}, "
        f"reserved={_format_size(snap['reserved'])}, "
        f"active={_format_size(snap['active'])}, "
        f"inactive={_format_size(snap['inactive'])}, "
        f"alloc_retries={snap['num_alloc_retries']}, ooms={snap['num_ooms']}",
        file=sys.stderr, flush=True,
    )


def _classify_release_outcome(snap_before: dict, snap_after: dict, requested: int,
                              freed: int, device: int = 0) -> str:
    """根据释放前后快照给出一个简单的诊断提示"""
    if not snap_before or not snap_after:
        return "无法获取显存快照，跳过诊断"
    # 计算 reserved / allocated 变化
    delta_reserved = snap_after['reserved'] - snap_before['reserved']
    delta_allocated = snap_after['allocated'] - snap_before['allocated']
    delta_inactive = snap_after['inactive'] - snap_before['inactive']

    # 设备总显存（从 torch_npu 属性读取，失败则跳过）
    try:
        import torch_npu
        total = torch_npu.npu.get_device_properties(device).total_memory
        free_device = total - snap_after['reserved']
    except Exception:
        total = None
        free_device = None

    # 如果释放后 total free < requested，说明总量不足
    if free_device is not None and free_device < requested:
        return (
            f"设备空闲不足：reserved={_format_size(snap_after['reserved'])} / "
            f"total={_format_size(total)}，剩余空闲={_format_size(free_device)} < "
            f"申请量={_format_size(requested)}；继续释放才可能满足"
        )

    # 如果释放量近似等于 inactive 增量，说明进入 allocator 内部碎片池
    if delta_inactive > 0 and abs(delta_inactive - freed) < freed * 0.3:
        return (
            f"释放空间进入 allocator inactive 池：inactive 增加 {_format_size(delta_inactive)}；"
            f"可能是大块连续空闲不足（碎片）"
        )

    # 如果 reserved 没变，allocated 下降约 freed，说明 active 被释放但 segment 被保留
    if abs(delta_reserved) < 1024 ** 2 and delta_allocated < -freed * 0.5:
        return (
            f"active 已释放约 {_format_size(-delta_allocated)}，但 reserved segment 未归还；"
            f"若重试仍 OOM，可能是 segment 内无足够连续块"
        )

    # 如果 reserved 明显下降
    if delta_reserved < -1024 ** 2:
        return f"reserved 下降 {_format_size(-delta_reserved)}，空间已归还设备"

    return "释放效果需结合下一次 OOM 判断"


def _try_release_once(swap_manager, required_size: int = None) -> int:
    """调用 SwapManager 的应急释放，返回释放字节数。
    现在策略：只释放单个 >= 申请量的连续块；不满足则返回 0，由上层决定是否 flush_all。
    """
    if swap_manager is None:
        return 0
    return swap_manager.emergency_release(required_size)


class oom_retry_scope:
    """
    上下文管理器：捕获块内抛出的 OOM RuntimeError，触发 lazy release 后重试。
    
    注意：被保护的代码块需要是“可重试”的——即失败不会产生副作用。
    典型用法是包裹一次完整的 forward + backward + step。
    """
    
    def __init__(self, swap_manager, max_retries: int = 3, required_size: int = None,
                 on_retry=None, empty_cache_after_release: bool = False,
                 flush_all_on_oom: bool = False):
        self.swap_manager = swap_manager
        self.max_retries = max(1, max_retries)
        self.required_size = required_size
        self.on_retry = on_retry  # callback(freed_bytes, attempt)
        self.empty_cache_after_release = empty_cache_after_release
        self.flush_all_on_oom = flush_all_on_oom
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if not _is_oom_error(exc_val):
            return False  # 不吞非 OOM 异常
        
        for attempt in range(1, self.max_retries + 1):
            # 上下文管理器只负责释放；调用方需自行重试。这里复用统一日志。
            freed = _handle_oom_and_retry(
                exc_val, self.swap_manager, attempt - 1, self.max_retries, self.required_size,
                self.empty_cache_after_release, self.flush_all_on_oom,
            )
            
            if self.on_retry:
                self.on_retry(freed, attempt)
            elif freed == 0:
                return False  # 没释放到东西，把原异常抛出去
            
            # 注意：上下文管理器无法真正重试内部代码块，这里只是尝试释放。
            # 调用方需要自己用 for/while 配合该 guard 重试，或者使用下面的 oom_retry 装饰器。
        
        return False


def _handle_oom_and_retry(e, swap_manager, attempt: int, max_retries: int,
                          required_size: int = None,
                          empty_cache_after_release: bool = False,
                          flush_all_on_oom: bool = False) -> int:
    """
    统一的 OOM 处理与日志：
    - 打印 OOM 信息与解析到的申请量
    - 打印释放前显存快照
    - 触发 emergency_release（或 flush_all_on_oom 时一次性清空延迟池）
    - 可选调用 torch_npu.npu.empty_cache() 归还完全空闲的 segment
    - 打印释放后显存快照与诊断
    - 返回释放字节数；返回 0 表示池子为空
    """
    device = swap_manager.device if swap_manager is not None else 0
    requested = _parse_oom_request_size(e)
    if required_size is None:
        required_size = requested

    print(f"[OOM-GUARD] OOM at attempt {attempt + 1}/{max_retries}: {e}",
          file=sys.stderr, flush=True)
    if requested is not None:
        print(f"[OOM-GUARD] Parsed requested size: {_format_size(requested)}",
              file=sys.stderr, flush=True)
    else:
        print("[OOM-GUARD] Could not parse requested size from error",
              file=sys.stderr, flush=True)

    snap_before = _get_npu_mem_snapshot(device)
    _log_mem_state(f"before release (attempt {attempt + 1})", device)

    if flush_all_on_oom and swap_manager is not None:
        print("[OOM-GUARD] flush_all_on_oom=True, draining entire lazy release pool",
              file=sys.stderr, flush=True)
        freed = swap_manager.flush_lazy_release_pool(count_stats=True)
    else:
        freed = _try_release_once(swap_manager, required_size)

    # 如果启用，释放后调用 empty_cache，把完全空闲的 segment 归还给设备
    if empty_cache_after_release and freed > 0:
        try:
            import torch_npu
            print("[OOM-GUARD] Calling torch_npu.npu.empty_cache() to release fully-free segments",
                  file=sys.stderr, flush=True)
            torch_npu.npu.empty_cache()
        except Exception as ec_err:
            print(f"[OOM-GUARD] empty_cache failed: {ec_err}", file=sys.stderr, flush=True)

    snap_after = _get_npu_mem_snapshot(device)
    _log_mem_state(
        f"after release  (attempt {attempt + 1}, freed={_format_size(freed)})", device
    )

    if freed > 0:
        diagnosis = _classify_release_outcome(snap_before, snap_after, requested or 0, freed, device)
        print(f"[OOM-GUARD] Diagnosis: {diagnosis}", file=sys.stderr, flush=True)

        if requested is not None and freed >= requested:
            print(f"[OOM-GUARD] Freed {_format_size(freed)} >= requested {_format_size(requested)}, retrying...",
                  file=sys.stderr, flush=True)
        elif requested is not None:
            print(f"[OOM-GUARD] Freed {_format_size(freed)} < requested {_format_size(requested)}, "
                  f"subsequent OOM likely means fragmentation or insufficient total memory",
                  file=sys.stderr, flush=True)
        else:
            print(f"[OOM-GUARD] Released {_format_size(freed)}, retrying...",
                  file=sys.stderr, flush=True)
    else:
        print(f"[OOM-GUARD] lazy pool empty, cannot release more",
              file=sys.stderr, flush=True)

    return freed


def oom_retry(max_retries: int = 3, required_size: int = None,
              empty_cache_after_release: bool = False,
              flush_all_on_oom: bool = False):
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
                    freed = _handle_oom_and_retry(
                        e, swap_manager, attempt, max_retries, required_size,
                        empty_cache_after_release, flush_all_on_oom,
                    )
                    if freed == 0:
                        raise
            raise last_exc
        return wrapper
    return decorator


def run_with_oom_retry(func, swap_manager, max_retries: int = 3, required_size: int = None,
                       empty_cache_after_release: bool = False,
                       flush_all_on_oom: bool = False,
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
            freed = _handle_oom_and_retry(
                e, swap_manager, attempt, max_retries, required_size,
                empty_cache_after_release, flush_all_on_oom,
            )
            if freed == 0:
                raise
    raise last_exc
