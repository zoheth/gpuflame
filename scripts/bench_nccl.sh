#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# GPUFlame - NCCL AllReduce Bandwidth Benchmark
# Measures real NVLink / NVSwitch aggregate bandwidth via NCCL
# ──────────────────────────────────────────────────────────────
set -euo pipefail

NCCL_DIR="${NCCL_DIR:-/tmp/nccl-tests}"
NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)}"

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║   GPUFlame - NCCL AllReduce Bandwidth Test                   ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

if [ "$NUM_GPUS" -lt 2 ]; then
    echo "[!] 仅检测到 $NUM_GPUS 张 GPU, NCCL 多卡测试需要至少 2 张"
    echo "    跳过 NCCL 测试"
    exit 0
fi

echo "[*] 检测到 $NUM_GPUS 张 GPU"

# Build nccl-tests if not present
if [ ! -x "$NCCL_DIR/build/all_reduce_perf" ]; then
    echo "[*] 正在编译 nccl-tests ..."
    if [ -d "$NCCL_DIR" ]; then
        rm -rf "$NCCL_DIR"
    fi
    git clone --depth 1 https://github.com/NVIDIA/nccl-tests.git "$NCCL_DIR"
    pushd "$NCCL_DIR" > /dev/null

    # Try with MPI first, fall back without
    if command -v mpirun &>/dev/null; then
        make MPI=1 -j"$(nproc)" 2>/dev/null || make -j"$(nproc)"
    else
        make -j"$(nproc)"
    fi
    popd > /dev/null
    echo "[*] nccl-tests 编译完成"
fi

echo ""
echo "─── AllReduce 测试 (消息 8B → 2GB, $NUM_GPUS GPUs) ───"
"$NCCL_DIR/build/all_reduce_perf" -b 8 -e 2G -f 2 -g "$NUM_GPUS"

echo ""
echo "─── AllGather 测试 ───"
"$NCCL_DIR/build/all_gather_perf" -b 8 -e 2G -f 2 -g "$NUM_GPUS"

echo ""
echo "─── ReduceScatter 测试 ───"
"$NCCL_DIR/build/reduce_scatter_perf" -b 8 -e 2G -f 2 -g "$NUM_GPUS"

echo ""
echo "[✓] NCCL 测试完成"
