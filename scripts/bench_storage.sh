#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# GPUFlame - Storage I/O Benchmark (fio)
# Simulates DataLoader-style tensor reads from NVMe / SSD
# ──────────────────────────────────────────────────────────────
set -euo pipefail

TEST_DIR="${FIO_TEST_DIR:-/tmp/gpuflame_fio}"
TEST_SIZE="${FIO_SIZE:-5G}"
RUNTIME="${FIO_RUNTIME:-10}"

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║   GPUFlame - Storage I/O Benchmark (fio)                     ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

if ! command -v fio &>/dev/null; then
    echo "[!] fio 未安装, 尝试自动安装 ..."
    if command -v apt-get &>/dev/null; then
        sudo apt-get install -y fio
    elif command -v yum &>/dev/null; then
        sudo yum install -y fio
    else
        echo "[✗] 无法自动安装 fio, 请手动安装"
        exit 1
    fi
fi

mkdir -p "$TEST_DIR"

echo "[*] 测试目录: $TEST_DIR"
echo "[*] 测试大小: $TEST_SIZE | 运行时间: ${RUNTIME}s"
echo ""

# ─── Sequential Read (模拟大文件/张量加载) ───
echo "─── 顺序读取 (Sequential Read, bs=1M) ───"
fio --name=seq_read \
    --rw=read \
    --direct=1 \
    --bs=1M \
    --size="$TEST_SIZE" \
    --numjobs=4 \
    --ioengine=libaio \
    --iodepth=32 \
    --runtime="$RUNTIME" \
    --group_reporting \
    --directory="$TEST_DIR"

echo ""

# ─── Sequential Write ───
echo "─── 顺序写入 (Sequential Write, bs=1M) ───"
fio --name=seq_write \
    --rw=write \
    --direct=1 \
    --bs=1M \
    --size="$TEST_SIZE" \
    --numjobs=4 \
    --ioengine=libaio \
    --iodepth=32 \
    --runtime="$RUNTIME" \
    --group_reporting \
    --directory="$TEST_DIR"

echo ""

# ─── Random Read (模拟小 batch 随机采样) ───
echo "─── 随机读取 (Random Read, bs=4K, 模拟随机采样) ───"
fio --name=rand_read \
    --rw=randread \
    --direct=1 \
    --bs=4k \
    --size="$TEST_SIZE" \
    --numjobs=4 \
    --ioengine=libaio \
    --iodepth=64 \
    --runtime="$RUNTIME" \
    --group_reporting \
    --directory="$TEST_DIR"

echo ""

# Cleanup
rm -f "$TEST_DIR"/seq_read.* "$TEST_DIR"/seq_write.* "$TEST_DIR"/rand_read.*
echo "[✓] 存储 I/O 测试完成, 临时文件已清理"
