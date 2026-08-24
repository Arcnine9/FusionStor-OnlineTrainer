#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
解析 train.py --mem-profile 生成的 mem_trace.jsonl，
输出 peak reserved / peak allocated / peak inactive（单位 GB）。

用法:
    /usr/bin/python parse_mem_trace.py [mem_trace.jsonl]
"""

import json
import sys
from pathlib import Path

log_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("mem_trace.jsonl")

if not log_file.exists():
    print(f"[ERROR] 找不到文件: {log_file}")
    sys.exit(1)

records = []
with open(log_file) as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))

if not records:
    print("[WARN] 日志为空")
    sys.exit(0)

peak_reserved_mb = max(r.get("reserved", 0) for r in records)
peak_allocated_mb = max(r.get("allocated", 0) for r in records)
peak_inactive_mb = max(r.get("inactive", 0) for r in records)

print(f"记录条数: {len(records)}")
print(f"Peak Reserved: {peak_reserved_mb:.2f} MB = {peak_reserved_mb/1024:.2f} GB")
print(f"Peak Allocated: {peak_allocated_mb:.2f} MB = {peak_allocated_mb/1024:.2f} GB")
print(f"Peak Inactive:  {peak_inactive_mb:.2f} MB = {peak_inactive_mb/1024:.2f} GB")
print(f"Fragmentation ratio (inactive/reserved): "
      f"{peak_inactive_mb/peak_reserved_mb*100:.2f}%" if peak_reserved_mb else "N/A")
