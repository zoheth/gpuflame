/*
 * GPUFlame - Cache Latency Microbenchmark
 * Part 2: Pointer-chasing to measure L1 / L2 / HBM real latency in cycles & ns
 *
 * Key techniques:
 *   - Random Hamiltonian cycle defeats spatial prefetcher
 *   - Serial data dependency chain prevents warp-level latency hiding
 *   - Iterations scaled to buffer size: must traverse ALL cache lines 2x+
 *     to ensure cache thrashing and true miss latency
 *   - For L2/HBM: inline PTX ld.global.cg bypasses L1
 *
 * Build:  nvcc -O3 latency.cu -o latency_test
 * Run:    ./latency_test
 */

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <numeric>
#include <algorithm>
#include <random>
#include <cmath>

#define GPU_CACHELINE_BYTES 128

// ──────────────────────────────────────────────────────────────
// Kernel 1: Normal load path (hits L1 → L2 hierarchy naturally)
// ──────────────────────────────────────────────────────────────
__global__ void pointer_chasing(int* ptrs,
                                long long iters,
                                long long* out_cycles,
                                int* dummy) {
    int current = 0;

    // In-kernel warmup to stabilize caches
    for (int i = 0; i < 2048; i++) {
        current = ptrs[current];
    }

    current = 0;
    long long start = clock64();

    for (long long i = 0; i < iters; i++) {
        current = ptrs[current];
    }

    long long end = clock64();
    *out_cycles = end - start;
    *dummy = current;
}

// ──────────────────────────────────────────────────────────────
// Kernel 2: ld.global.cg bypasses L1, loads via L2 only
// For data exceeding L2, this exposes true DRAM latency
// ──────────────────────────────────────────────────────────────
__global__ void pointer_chasing_bypass_l1(int* ptrs,
                                          long long iters,
                                          long long* out_cycles,
                                          int* dummy) {
    int current = 0;

    for (int i = 0; i < 2048; i++) {
        int next;
        asm volatile("ld.global.cg.s32 %0, [%1];"
                     : "=r"(next) : "l"(ptrs + current));
        current = next;
    }

    current = 0;
    long long start = clock64();

    for (long long i = 0; i < iters; i++) {
        int next;
        asm volatile("ld.global.cg.s32 %0, [%1];"
                     : "=r"(next) : "l"(ptrs + current));
        current = next;
    }

    long long end = clock64();
    *out_cycles = end - start;
    *dummy = current;
}

// ──────────────────────────────────────────────────────────────
enum CachePolicy { NORMAL, BYPASS_L1 };

void measure_latency(const char* name, size_t size_bytes, CachePolicy policy) {
    int num_elements = size_bytes / sizeof(int);
    if (num_elements < 2) {
        fprintf(stderr, "Buffer too small: %zu bytes\n", size_bytes);
        return;
    }

    // CRITICAL: iterations must cover ALL unique cache lines at least 2x
    // to ensure the cache is fully thrashed and we measure steady-state miss latency.
    // num_elements steps = 1 full Hamiltonian cycle = every element visited once.
    // For small buffers, use a minimum to get stable timing.
    long long num_cachelines = (long long)size_bytes / GPU_CACHELINE_BYTES;
    long long min_iters = 100000;  // minimum for timing stability
    long long iters = std::max(min_iters, num_cachelines * 3);

    // Cap to avoid excessively long runs (>15s at ~400 cycles/load @ 2.5GHz)
    long long max_iters = 30000000LL;  // ~5s at 400 cyc/load @ 2.5GHz
    iters = std::min(iters, max_iters);

    // Generate a random permutation
    std::vector<int> perm(num_elements);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(42);
    std::shuffle(perm.begin(), perm.end(), rng);

    // Wire up as a single Hamiltonian cycle
    std::vector<int> linked_list(num_elements);
    for (int i = 0; i < num_elements - 1; i++) {
        linked_list[perm[i]] = perm[i + 1];
    }
    linked_list[perm[num_elements - 1]] = perm[0];

    // Allocate device memory
    int *d_ptrs, *d_dummy;
    long long *d_cycles;
    cudaMalloc(&d_ptrs, size_bytes);
    cudaMalloc(&d_cycles, sizeof(long long));
    cudaMalloc(&d_dummy, sizeof(int));
    cudaMemcpy(d_ptrs, linked_list.data(), size_bytes, cudaMemcpyHostToDevice);

    // Warmup pass
    long long warmup_iters = std::min(iters, (long long)100000);
    if (policy == BYPASS_L1)
        pointer_chasing_bypass_l1<<<1, 1>>>(d_ptrs, warmup_iters, d_cycles, d_dummy);
    else
        pointer_chasing<<<1, 1>>>(d_ptrs, warmup_iters, d_cycles, d_dummy);
    cudaDeviceSynchronize();

    // Measurement pass (run 3 times, take median)
    long long measurements[3];
    for (int t = 0; t < 3; t++) {
        if (policy == BYPASS_L1)
            pointer_chasing_bypass_l1<<<1, 1>>>(d_ptrs, iters, d_cycles, d_dummy);
        else
            pointer_chasing<<<1, 1>>>(d_ptrs, iters, d_cycles, d_dummy);
        cudaDeviceSynchronize();
        cudaMemcpy(&measurements[t], d_cycles, sizeof(long long), cudaMemcpyDeviceToHost);
    }

    std::sort(measurements, measurements + 3);
    long long h_cycles = measurements[1];

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    double sm_clock_mhz = prop.clockRate / 1000.0;

    double cycles_per_load = (double)h_cycles / iters;
    double ns_per_load = (cycles_per_load / sm_clock_mhz) * 1000.0;

    const char* policy_tag = (policy == BYPASS_L1) ? " [cg]" : "";

    // Cache line coverage: what fraction of unique cache lines were likely touched.
    // In a random Hamiltonian cycle, after visiting N elements out of total T,
    // each mapping to one of C=T/(cacheline/sizeof(int)) cache lines,
    // expected unique cache lines hit ≈ C * (1 - e^(-N*elems_per_cl / T))
    int elems_per_cl = GPU_CACHELINE_BYTES / sizeof(int);
    double total_cls = (double)num_elements / elems_per_cl;
    double cl_coverage = 1.0 - exp(-(double)iters * elems_per_cl / num_elements);

    printf("  [ %-10s ]  %7zu KB  |  %7.1f Cycles  |  %6.1f ns  | CL %4.0f%% %s\n",
           name, size_bytes / 1024, cycles_per_load, ns_per_load,
           cl_coverage * 100.0, policy_tag);

    cudaFree(d_ptrs);
    cudaFree(d_cycles);
    cudaFree(d_dummy);
}

int main() {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    printf("╔═══════════════════════════════════════════════════════════════════╗\n");
    printf("║   GPUFlame - Cache & Memory Latency Microbenchmark              ║\n");
    printf("║   Method: Pointer Chasing (defeats HW prefetcher)               ║\n");
    printf("╚═══════════════════════════════════════════════════════════════════╝\n\n");
    printf("  Device    : %s\n", prop.name);
    printf("  SM Clock  : %.0f MHz\n", prop.clockRate / 1000.0);
    printf("  L2 Cache  : %.2f MB\n", prop.l2CacheSize / (1024.0 * 1024.0));
    printf("  Mem Clock : %.0f MHz (effective)\n", prop.memoryClockRate / 1000.0);
    printf("  CL Size   : %d B (assumed)\n\n", GPU_CACHELINE_BYTES);

    printf("  CL%% = cache line coverage (>95%% = fully thrashed)\n\n");

    // ─── Main 3-tier measurement ───
    printf("  ┌────────────┬───────────┬─────────────────┬──────────┬────────┐\n");
    printf("  │  层级       │  数据块    │  周期延迟        │  绝对延迟 │  CL覆盖 │\n");
    printf("  ├────────────┼───────────┼─────────────────┼──────────┼────────┤\n");

    measure_latency("L1 Cache",   16UL * 1024, NORMAL);
    measure_latency("L2 Cache",   4UL * 1024 * 1024, BYPASS_L1);
    measure_latency("HBM (DRAM)", 256UL * 1024 * 1024, BYPASS_L1);

    printf("  └────────────┴───────────┴─────────────────┴──────────┴────────┘\n");

    // ─── Full staircase sweep ───
    printf("\n  ── 完整延迟阶梯 (Latency Staircase) ──\n");
    printf("  (耐心等待: 大缓冲区需要数百万次迭代确保覆盖)\n\n");

    struct { const char* name; size_t kb; CachePolicy p; } sweep[] = {
        {"4 KB",       4,      NORMAL},
        {"8 KB",       8,      NORMAL},
        {"16 KB",      16,     NORMAL},
        {"32 KB",      32,     NORMAL},
        {"64 KB",      64,     NORMAL},
        {"128 KB",     128,    NORMAL},
        {"256 KB",     256,    BYPASS_L1},
        {"1 MB",       1024,   BYPASS_L1},
        {"4 MB",       4096,   BYPASS_L1},
        {"16 MB",      16384,  BYPASS_L1},
        {"32 MB",      32768,  BYPASS_L1},
        {"48 MB",      49152,  BYPASS_L1},
        {"64 MB",      65536,  BYPASS_L1},
        {"96 MB",      98304,  BYPASS_L1},
        {"128 MB",     131072, BYPASS_L1},
        {"256 MB",     262144, BYPASS_L1},
    };

    for (auto& s : sweep) {
        measure_latency(s.name, s.kb * 1024UL, s.p);
    }

    printf("\n  注: [cg] = ld.global.cg 绕过 L1, 直接测 L2/DRAM 路径\n");
    printf("  注: CL%% = 估算的 cache line 覆盖率, >95%% 表示缓存被充分淘汰\n");
    printf("  注: 延迟阶梯中, 跳变点 ≈ 缓存容量边界\n\n");

    return 0;
}
