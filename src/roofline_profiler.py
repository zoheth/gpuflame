#!/usr/bin/env python3
"""
GPUFlame - Roofline & Storage Hierarchy Profiler
Part 1: Macro topology query + dynamic roofline benchmarks (Python/PyTorch)
"""

import torch
import subprocess
import sys
import json
from datetime import datetime


def run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "N/A"


def static_probe(results: dict):
    print("=" * 65)
    print(" 1. 静态硬件拓扑与参数查询 (Static Topology & Specs)")
    print("=" * 65)

    if not torch.cuda.is_available():
        print("未检测到可用的 CUDA 环境！")
        return

    num_gpus = torch.cuda.device_count()
    print(f"[*] 检测到 {num_gpus} 张 GPU")
    results["num_gpus"] = num_gpus
    results["gpus"] = []

    for i in range(num_gpus):
        props = torch.cuda.get_device_properties(i)
        # PyTorch attribute name is L2_cache_size (capital L), not l2_cache_size
        l2_bytes = getattr(props, 'L2_cache_size', 0) or getattr(props, 'l2_cache_size', 0)
        l2_mb = l2_bytes / (1024 ** 2)
        vram_gb = props.total_mem / (1024 ** 3) if hasattr(props, 'total_mem') else props.total_memory / (1024 ** 3)
        gpu_info = {
            "index": i,
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "sm_count": props.multi_processor_count,
            "vram_gb": round(vram_gb, 2),
            "l2_cache_mb": round(l2_mb, 2),
        }
        results["gpus"].append(gpu_info)
        print(f"  [GPU {i}] {props.name} | Compute Capability {props.major}.{props.minor}")
        print(f"   ├─ SM 数量 : {props.multi_processor_count}")
        print(f"   ├─ VRAM 容量: {vram_gb:.2f} GB")
        print(f"   └─ L2 Cache : {l2_mb:.2f} MB")

    # NVLink topology
    print("\n[*] NVLink & GPU 互联拓扑矩阵 (nvidia-smi topo)")
    topo = run_cmd("nvidia-smi topo -m")
    if topo != "N/A":
        topo_lines = topo.split('\n')[:num_gpus + 1]
        for line in topo_lines:
            print(f"  {line}")
        results["nvlink_topo"] = topo_lines
    else:
        print("  - 无法获取拓扑信息")

    # InfiniBand / RoCE
    print("\n[*] 节点间网络接口 (InfiniBand / RoCE)")
    ib_stat = run_cmd("ibstat | grep -E 'CA type|Rate|State' | head -n 6")
    if ib_stat and ib_stat != "N/A":
        for line in ib_stat.split('\n'):
            print(f"  {line.strip()}")
        results["ib_status"] = ib_stat
    else:
        print("  - 未检测到 InfiniBand 网卡或驱动")
        results["ib_status"] = None

    # CUDA driver & runtime versions
    driver_ver = run_cmd("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1")
    cuda_ver = run_cmd("nvcc --version | grep release | awk '{print $6}' | sed 's/,//'")
    print(f"\n[*] CUDA 驱动版本: {driver_ver} | NVCC 版本: {cuda_ver}")
    results["driver_version"] = driver_ver
    results["cuda_version"] = cuda_ver


def time_kernel(func, iters=20, warmup=5):
    """使用 CUDA Event 精确计时，绕开 Python 解释器误差"""
    for _ in range(warmup):
        func()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        func()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


def dynamic_benchmark(results: dict):
    print("\n" + "=" * 65)
    print(" 2. 动态极限性能压测 (Dynamic Roofline Benchmarks)")
    print("=" * 65)

    if not torch.cuda.is_available():
        return

    device = torch.device('cuda:0')
    results["benchmarks"] = {}

    # [1] HBM 带宽 (STREAM-like)
    # 512MB 大张量击穿 L2 Cache (H100=50MB, B200=126MB)
    N = (512 * 1024 ** 2) // 4  # float32 elements
    a = torch.randn(N, dtype=torch.float32, device=device)
    b = torch.randn(N, dtype=torch.float32, device=device)
    c = torch.empty_like(a)

    ms = time_kernel(lambda: torch.add(a, b, out=c), iters=50)
    bytes_transferred = 3 * N * 4  # read a + read b + write c
    hbm_bw = (bytes_transferred / 1e12) / (ms / 1000.0)
    print(f"[*] HBM 实际读写带宽           : {hbm_bw:.2f} TB/s (数据量: 512MB)")
    results["benchmarks"]["hbm_bandwidth_tbps"] = round(hbm_bw, 3)

    # [2] Tensor Core TFLOPS (FP16 GEMM)
    dim = 8192
    A = torch.randn(dim, dim, dtype=torch.float16, device=device)
    B = torch.randn(dim, dim, dtype=torch.float16, device=device)

    ms = time_kernel(lambda: torch.matmul(A, B), iters=50)
    flops = 2 * (dim ** 3)
    tflops = (flops / 1e12) / (ms / 1000.0)
    print(f"[*] FP16 Tensor Core 实际算力  : {tflops:.2f} TFLOPS (矩阵: {dim}x{dim})")
    results["benchmarks"]["fp16_tflops"] = round(tflops, 2)

    # [3] FP32 CUDA Core baseline
    A32 = torch.randn(4096, 4096, dtype=torch.float32, device=device)
    B32 = torch.randn(4096, 4096, dtype=torch.float32, device=device)
    ms32 = time_kernel(lambda: torch.matmul(A32, B32), iters=30)
    flops32 = 2 * (4096 ** 3)
    tflops32 = (flops32 / 1e12) / (ms32 / 1000.0)
    print(f"[*] FP32 CUDA Core 实际算力    : {tflops32:.2f} TFLOPS (矩阵: 4096x4096)")
    results["benchmarks"]["fp32_tflops"] = round(tflops32, 2)

    # [4] PCIe H2D 带宽 (pinned memory)
    host_tensor = torch.randn(N, dtype=torch.float32).pin_memory()
    ms = time_kernel(lambda: c.copy_(host_tensor, non_blocking=True), iters=20)
    pcie_bw = (N * 4 / 1e9) / (ms / 1000.0)
    print(f"[*] PCIe H2D 投喂带宽 (锁页)   : {pcie_bw:.2f} GB/s")
    results["benchmarks"]["pcie_h2d_gbps"] = round(pcie_bw, 2)

    # [5] PCIe D2H 带宽
    host_recv = torch.empty(N, dtype=torch.float32).pin_memory()
    ms = time_kernel(lambda: host_recv.copy_(c, non_blocking=True), iters=20)
    pcie_d2h = (N * 4 / 1e9) / (ms / 1000.0)
    print(f"[*] PCIe D2H 回传带宽 (锁页)   : {pcie_d2h:.2f} GB/s")
    results["benchmarks"]["pcie_d2h_gbps"] = round(pcie_d2h, 2)

    # [6] NVLink P2P
    if torch.cuda.device_count() >= 2:
        c_gpu1 = torch.empty(N, dtype=torch.float32, device='cuda:1')
        ms = time_kernel(lambda: c_gpu1.copy_(c), iters=20)
        p2p_bw = (N * 4 / 1e9) / (ms / 1000.0)
        print(f"[*] NVLink P2P (GPU0→GPU1)     : {p2p_bw:.2f} GB/s (单向点对点)")
        results["benchmarks"]["nvlink_p2p_gbps"] = round(p2p_bw, 2)

        # Bidirectional
        c_gpu0_back = torch.empty(N, dtype=torch.float32, device='cuda:0')
        d1_data = torch.randn(N, dtype=torch.float32, device='cuda:1')

        def bidi_copy():
            c_gpu1.copy_(c, non_blocking=True)
            c_gpu0_back.copy_(d1_data, non_blocking=True)

        ms = time_kernel(bidi_copy, iters=20)
        bidi_bw = (2 * N * 4 / 1e9) / (ms / 1000.0)
        print(f"[*] NVLink P2P 双向聚合        : {bidi_bw:.2f} GB/s")
        results["benchmarks"]["nvlink_bidi_gbps"] = round(bidi_bw, 2)
    else:
        print("[*] 仅单卡环境，跳过 NVLink P2P 测试")

    # Cleanup
    del a, b, c, A, B, A32, B32, host_tensor, host_recv
    torch.cuda.empty_cache()


def compute_roofline_summary(results: dict):
    """计算 Roofline 关键参数"""
    bm = results.get("benchmarks", {})
    hbm_bw = bm.get("hbm_bandwidth_tbps", 0)
    fp16_peak = bm.get("fp16_tflops", 0)
    fp32_peak = bm.get("fp32_tflops", 0)

    if hbm_bw > 0:
        print("\n" + "=" * 65)
        print(" 3. Roofline 模型关键拐点 (Arithmetic Intensity Ridgeline)")
        print("=" * 65)
        if fp16_peak > 0:
            ridge_fp16 = fp16_peak / hbm_bw  # FLOP/Byte
            print(f"[*] FP16 拐点算术强度: {ridge_fp16:.1f} FLOP/Byte")
            print(f"    → OI < {ridge_fp16:.1f} 的算子受限于带宽墙 (Memory-Bound)")
            print(f"    → OI > {ridge_fp16:.1f} 的算子受限于算力墙 (Compute-Bound)")
            results["roofline_fp16_ridge"] = round(ridge_fp16, 1)
        if fp32_peak > 0:
            ridge_fp32 = fp32_peak / hbm_bw
            print(f"[*] FP32 拐点算术强度: {ridge_fp32:.1f} FLOP/Byte")
            results["roofline_fp32_ridge"] = round(ridge_fp32, 1)


def main():
    results = {
        "timestamp": datetime.now().isoformat(),
        "tool": "gpuflame",
        "phase": "roofline_profiler",
    }

    static_probe(results)
    dynamic_benchmark(results)
    compute_roofline_summary(results)

    # Dump JSON report
    report_path = "report_roofline.json"
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n[✓] 完整报告已保存至: {report_path}")


if __name__ == '__main__':
    main()
