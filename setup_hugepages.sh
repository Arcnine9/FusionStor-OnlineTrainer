#!/bin/bash
# 清理旧 hugepage 文件并放开 /dev/hugepages 权限，使非 root 用户可运行 SPDK。
# 需要 sudo 执行一次。

set -e

echo "[INFO] Cleaning stale SPDK/DPDK hugepage files..."
rm -f /dev/hugepages/spdk* /dev/hugepages/rte* 2>/dev/null || true
rm -rf /tmp/dpdk /tmp/spdk* 2>/dev/null || true

echo "[INFO] Setting /dev/hugepages permissions to 1777..."
chmod 1777 /dev/hugepages

echo "[INFO] Current hugepage status:"
cat /proc/meminfo | grep -i huge || true
ls -ld /dev/hugepages

echo "[OK] Done. Now you can run tests as user8 without sudo."
