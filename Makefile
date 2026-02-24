NVCC       ?= nvcc
NVCC_FLAGS  = -O3
BUILD_DIR   = build

.PHONY: all clean latency run-roofline run-latency run-nccl run-storage run-all help

all: latency

# ── Build targets ──────────────────────────────────────────────
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

latency: $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) src/latency.cu -o $(BUILD_DIR)/latency_test

# ── Run targets ────────────────────────────────────────────────
run-roofline:
	@echo ""
	@python3 src/roofline_profiler.py

run-latency: latency
	@echo ""
	@$(BUILD_DIR)/latency_test

run-nccl:
	@bash scripts/bench_nccl.sh

run-storage:
	@bash scripts/bench_storage.sh

# Run everything except IB (which needs multi-node)
run-all: run-roofline run-latency
	@echo ""
	@echo "══════════════════════════════════════════════════════════════"
	@echo " 单节点测试全部完成. 跨节点测试请手动执行:"
	@echo "   make run-nccl      - NCCL 多卡集合通信 (需要 ≥2 GPU)"
	@echo "   make run-storage   - 磁盘 I/O (需要 fio)"
	@echo "   bash scripts/bench_ib.sh server|client <IP>"
	@echo "══════════════════════════════════════════════════════════════"

clean:
	rm -rf $(BUILD_DIR)

help:
	@echo "GPUFlame - GPU Roofline & Storage Hierarchy Profiler"
	@echo ""
	@echo "构建:"
	@echo "  make              编译 CUDA latency 测试"
	@echo "  make clean        清理构建产物"
	@echo ""
	@echo "运行:"
	@echo "  make run-all      运行全部单节点测试 (roofline + latency)"
	@echo "  make run-roofline Python 宏观拓扑 + Roofline 压测"
	@echo "  make run-latency  CUDA C++ 缓存延迟微基准"
	@echo "  make run-nccl     NCCL 多卡 AllReduce 带宽 (≥2 GPU)"
	@echo "  make run-storage  fio 磁盘 I/O 基准测试"
	@echo ""
	@echo "跨节点:"
	@echo "  bash scripts/bench_ib.sh server           节点A: 启动IB服务端"
	@echo "  bash scripts/bench_ib.sh client <IP>      节点B: 连接并测试"
	@echo ""
	@echo "环境变量:"
	@echo "  NCCL_DIR       nccl-tests 路径 (默认: /tmp/nccl-tests)"
	@echo "  FIO_TEST_DIR   fio 测试目录 (默认: /tmp/gpuflame_fio)"
	@echo "  FIO_SIZE       fio 测试文件大小 (默认: 5G)"
	@echo "  IB_DEVICE      IB 网卡名 (默认: mlx5_0)"
	@echo "  NUM_GPUS       NCCL 使用 GPU 数 (默认: 自动检测)"
