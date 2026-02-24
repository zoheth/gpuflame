#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# GPUFlame - InfiniBand / RDMA Benchmark
# Tests cross-node RDMA write bandwidth and latency
# ──────────────────────────────────────────────────────────────
set -euo pipefail

ROLE="${1:-}"
REMOTE_IP="${2:-}"
IB_DEV="${IB_DEVICE:-mlx5_0}"

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║   GPUFlame - InfiniBand RDMA Benchmark                      ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

# Check prerequisites
for cmd in ib_write_bw ib_write_lat; do
    if ! command -v "$cmd" &>/dev/null; then
        echo "[!] $cmd 未找到, 请安装: sudo apt-get install perftest"
        exit 1
    fi
done

# Check IB device
if ! ibstat "$IB_DEV" &>/dev/null 2>&1; then
    echo "[!] IB 设备 $IB_DEV 不可用"
    echo "    可用设备:"
    ibstat 2>/dev/null | grep "CA '" || echo "    (无)"
    echo ""
    echo "    设置环境变量 IB_DEVICE 指定设备, 例如: IB_DEVICE=mlx5_1"
    exit 1
fi

usage() {
    echo "用法:"
    echo "  节点 A (服务端):  $0 server"
    echo "  节点 B (客户端):  $0 client <服务端IP>"
    echo ""
    echo "环境变量:"
    echo "  IB_DEVICE  - IB 网卡设备名 (默认: mlx5_0)"
}

case "$ROLE" in
    server)
        echo "[*] 启动服务端模式, 设备: $IB_DEV"
        echo "[*] 等待客户端连接 ..."
        echo ""
        echo "─── RDMA Write 带宽测试 (服务端) ───"
        ib_write_bw -d "$IB_DEV" --report_gbits
        ;;
    client)
        if [ -z "$REMOTE_IP" ]; then
            echo "[✗] 缺少服务端 IP 地址"
            usage
            exit 1
        fi
        echo "[*] 启动客户端模式, 连接到: $REMOTE_IP, 设备: $IB_DEV"
        echo ""
        echo "─── RDMA Write 带宽测试 ───"
        ib_write_bw -d "$IB_DEV" --report_gbits "$REMOTE_IP"
        echo ""
        echo "─── RDMA Write 延迟测试 ───"
        ib_write_lat -d "$IB_DEV" "$REMOTE_IP"
        echo ""
        echo "[✓] IB 测试完成"
        ;;
    *)
        usage
        exit 1
        ;;
esac
