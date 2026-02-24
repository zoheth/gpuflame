#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# GPUFlame - One-shot runner
# Usage: ./run.sh [all|roofline|latency|nccl|storage]
# ──────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-all}"

banner() {
    echo ""
    echo "  ██████╗ ██████╗ ██╗   ██╗███████╗██╗      █████╗ ███╗   ███╗███████╗"
    echo "  ██╔════╝ ██╔══██╗██║   ██║██╔════╝██║     ██╔══██╗████╗ ████║██╔════╝"
    echo "  ██║  ███╗██████╔╝██║   ██║█████╗  ██║     ███████║██╔████╔██║█████╗  "
    echo "  ██║   ██║██╔═══╝ ██║   ██║██╔══╝  ██║     ██╔══██║██║╚██╔╝██║██╔══╝  "
    echo "  ╚██████╔╝██║     ╚██████╔╝██║     ███████╗██║  ██║██║ ╚═╝ ██║███████╗"
    echo "   ╚═════╝ ╚═╝      ╚═════╝ ╚═╝     ╚══════╝╚═╝  ╚═╝╚═╝     ╚═╝╚══════╝"
    echo ""
    echo "  GPU Roofline & Storage Hierarchy Profiler"
    echo "  ─────────────────────────────────────────"
    echo ""
}

run_roofline() {
    echo "━━━ Phase 1: Python Roofline Profiler ━━━"
    python3 src/roofline_profiler.py
}

run_latency() {
    echo "━━━ Phase 2: CUDA C++ Cache Latency ━━━"
    if [ ! -f build/latency_test ]; then
        echo "[*] 编译 latency.cu ..."
        mkdir -p build
        nvcc -O3 src/latency.cu -o build/latency_test
    fi
    ./build/latency_test
}

run_nccl() {
    echo "━━━ Phase 3: NCCL Collective Bandwidth ━━━"
    bash scripts/bench_nccl.sh
}

run_storage() {
    echo "━━━ Phase 4: Storage I/O (fio) ━━━"
    bash scripts/bench_storage.sh
}

banner

case "$MODE" in
    all)
        run_roofline
        echo ""
        run_latency
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "  单节点核心测试完成. 可选追加测试:"
        echo "    ./run.sh nccl     多卡 NCCL 集合通信"
        echo "    ./run.sh storage  磁盘 I/O 基准"
        echo "    bash scripts/bench_ib.sh server|client <IP>  跨节点 IB"
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        ;;
    roofline) run_roofline ;;
    latency)  run_latency ;;
    nccl)     run_nccl ;;
    storage)  run_storage ;;
    *)
        echo "用法: $0 [all|roofline|latency|nccl|storage]"
        exit 1
        ;;
esac
