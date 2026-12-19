/// @file test_workloads.cpp
/// @brief Level 2 verification of reduction, naive/tiled GEMM, and 1D stencil workloads.

#include "architecture/gpu_architecture.hpp"
#include "memory/memory_space.hpp"
#include "simulator/cycle_simulator.hpp"
#include "workloads/matrix_multiply/matrix_multiply.hpp"
#include "workloads/reduction/reduction.hpp"
#include "workloads/stencil/stencil.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <vector>

using namespace jpgpu;

TEST(WorkloadTest, ParallelReductionFP32MultiBlockWithTail) {
    GPUConfig cfg;
    cfg.compute.num_gpcs = 1;
    cfg.compute.tpcs_per_gpc = 1;
    cfg.compute.sms_per_tpc = 2;
    cfg.compute.num_compute_units = 2;
    CycleSimulator sim{GPUArchitecture(cfg)};

    constexpr uint32_t N = 300;           // 3 blocks * 128 threads = 384 (84 tail threads padded with 0)
    constexpr uint32_t block_size = 128;
    constexpr uint32_t grid_size = (N + block_size - 1u) / block_size;

    MemorySpace mem(1024 * 1024);
    const uint64_t d_in = mem.allocate(N * sizeof(float));
    const uint64_t d_out = mem.allocate(grid_size * sizeof(float));

    std::vector<float> h_in(N);
    double expected_total = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        h_in[i] = static_cast<float>((i % 7u) + 1u);
        expected_total += h_in[i];
    }
    mem.copy_to_device(d_in, h_in.data(), N * sizeof(float));

    KernelLaunch launch;
    launch.name = "reduction_f32";
    launch.grid_dim = Dim3{grid_size, 1, 1};
    launch.block_dim = Dim3{block_size, 1, 1};
    launch.regs_per_thread = 32;
    launch.shared_mem_bytes = block_size * sizeof(float);
    launch.program = workloads::build_reduction_f32_program();
    launch.params = {d_in, d_out, N};

    const CycleStats stats = sim.run(launch, mem);
    EXPECT_GT(stats.total_cycles, 0u);
    EXPECT_GT(stats.stall_barrier + stats.stall_data_dependency, 0u);
    EXPECT_EQ(stats.shared_mem_bank_conflicts, 0u);  // sequential addressing

    std::vector<float> partial(grid_size, 0.0f);
    mem.copy_from_device(partial.data(), d_out, grid_size * sizeof(float));
    double gpu_total = 0.0;
    for (float p : partial) {
        gpu_total += p;
    }
    EXPECT_NEAR(gpu_total, expected_total, 1e-3);
}

TEST(WorkloadTest, GemmNaiveVsTiledCorrectnessAndCacheReuse) {
    GPUConfig cfg;
    cfg.compute.num_gpcs = 1;
    cfg.compute.tpcs_per_gpc = 1;
    cfg.compute.sms_per_tpc = 4;
    cfg.compute.num_compute_units = 4;
    CycleSimulator sim{GPUArchitecture(cfg)};

    constexpr uint32_t N = 16;
    constexpr uint32_t TILE = 8;
    constexpr uint32_t grid = N / TILE;

    MemorySpace mem(1024 * 1024);
    const uint64_t d_a = mem.allocate(N * N * sizeof(float));
    const uint64_t d_b = mem.allocate(N * N * sizeof(float));
    const uint64_t d_c_naive = mem.allocate(N * N * sizeof(float));
    const uint64_t d_c_tiled = mem.allocate(N * N * sizeof(float));

    std::vector<float> h_a(N * N), h_b(N * N), h_ref(N * N, 0.0f);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            h_a[r * N + c] = static_cast<float>((r * 3u + c) % 5u) * 0.5f;
            h_b[r * N + c] = static_cast<float>((r + c * 2u) % 4u) * 0.25f;
        }
    }
    for (uint32_t r = 0; r < N; ++r) {
        for (uint32_t c = 0; c < N; ++c) {
            float sum = 0.0f;
            for (uint32_t k = 0; k < N; ++k) {
                sum += h_a[r * N + k] * h_b[k * N + c];
            }
            h_ref[r * N + c] = sum;
        }
    }
    mem.copy_to_device(d_a, h_a.data(), h_a.size() * sizeof(float));
    mem.copy_to_device(d_b, h_b.data(), h_b.size() * sizeof(float));

    KernelLaunch naive_launch;
    naive_launch.name = "gemm_naive_f32";
    naive_launch.grid_dim = Dim3{grid, grid, 1};
    naive_launch.block_dim = Dim3{TILE, TILE, 1};
    naive_launch.regs_per_thread = 32;
    naive_launch.program = workloads::build_gemm_naive_f32_program();
    naive_launch.params = {d_a, d_b, d_c_naive, N};

    const CycleStats naive_stats = sim.run(naive_launch, mem);
    EXPECT_EQ(naive_stats.fp32_ops, 2ULL * N * N * N);

    std::vector<float> h_naive(N * N, 0.0f);
    mem.copy_from_device(h_naive.data(), d_c_naive, h_naive.size() * sizeof(float));
    for (uint32_t i = 0; i < N * N; ++i) {
        EXPECT_NEAR(h_naive[i], h_ref[i], 1e-4f);
    }

    KernelLaunch tiled_launch;
    tiled_launch.name = "gemm_tiled_f32";
    tiled_launch.grid_dim = Dim3{grid, grid, 1};
    tiled_launch.block_dim = Dim3{TILE, TILE, 1};
    tiled_launch.regs_per_thread = 40;
    tiled_launch.shared_mem_bytes = 2u * TILE * (TILE + 1u) * sizeof(float);
    tiled_launch.program = workloads::build_gemm_tiled_f32_program(TILE, true);
    tiled_launch.params = {d_a, d_b, d_c_tiled, N};

    const CycleStats tiled_stats = sim.run(tiled_launch, mem);
    EXPECT_EQ(tiled_stats.fp32_ops, 2ULL * N * N * N);
    EXPECT_GT(tiled_stats.shared_mem_accesses, 0u);
    EXPECT_LT(tiled_stats.global_mem_transactions, naive_stats.global_mem_transactions);

    std::vector<float> h_tiled(N * N, 0.0f);
    mem.copy_from_device(h_tiled.data(), d_c_tiled, h_tiled.size() * sizeof(float));
    for (uint32_t i = 0; i < N * N; ++i) {
        EXPECT_NEAR(h_tiled[i], h_ref[i], 1e-4f);
    }
}

TEST(WorkloadTest, Stencil1DFP32AndFP64MatchReference) {
    GPUConfig cfg;
    cfg.compute.num_gpcs = 1;
    cfg.compute.tpcs_per_gpc = 1;
    cfg.compute.sms_per_tpc = 4;
    cfg.compute.num_compute_units = 4;
    CycleSimulator sim{GPUArchitecture(cfg)};

    // FP32
    {
        constexpr uint32_t N = 512;
        MemorySpace mem(1024 * 1024);
        const uint64_t d_in = mem.allocate(N * sizeof(float));
        const uint64_t d_out = mem.allocate(N * sizeof(float));

        std::vector<float> h_in(N), h_out(N, 0.0f);
        for (uint32_t i = 0; i < N; ++i) {
            h_in[i] = static_cast<float>(i) * 0.5f;
        }
        mem.copy_to_device(d_in, h_in.data(), N * sizeof(float));

        KernelLaunch launch;
        launch.grid_dim = Dim3{4, 1, 1};
        launch.block_dim = Dim3{128, 1, 1};
        launch.regs_per_thread = 32;
        launch.program = workloads::build_stencil1d_f32_program();
        launch.params = {d_in, d_out, N};

        const CycleStats stats = sim.run(launch, mem);
        EXPECT_EQ(stats.fp32_ops, static_cast<uint64_t>(N - 2u) * 5ULL);  // 1 FMUL + 2 FFMA = 5 FLOPs
        EXPECT_GT(stats.l1_hits, 0u);  // spatial reuse across idx-1, idx, idx+1

        mem.copy_from_device(h_out.data(), d_out, N * sizeof(float));
        for (uint32_t i = 1; i + 1 < N; ++i) {
            const float ref = 0.25f * h_in[i - 1] + 0.5f * h_in[i] + 0.25f * h_in[i + 1];
            EXPECT_FLOAT_EQ(h_out[i], ref);
        }
    }

    // FP64
    {
        constexpr uint32_t N = 256;
        MemorySpace mem(1024 * 1024);
        const uint64_t d_in = mem.allocate(N * sizeof(double));
        const uint64_t d_out = mem.allocate(N * sizeof(double));

        std::vector<double> h_in(N), h_out(N, 0.0);
        for (uint32_t i = 0; i < N; ++i) {
            h_in[i] = static_cast<double>(i) * 1.25;
        }
        mem.copy_to_device(d_in, h_in.data(), N * sizeof(double));

        KernelLaunch launch;
        launch.grid_dim = Dim3{2, 1, 1};
        launch.block_dim = Dim3{128, 1, 1};
        launch.regs_per_thread = 32;
        launch.program = workloads::build_stencil1d_f64_program();
        launch.params = {d_in, d_out, N};

        const CycleStats stats = sim.run(launch, mem);
        EXPECT_EQ(stats.fp64_ops, static_cast<uint64_t>(N - 2u) * 5ULL);

        mem.copy_from_device(h_out.data(), d_out, N * sizeof(double));
        for (uint32_t i = 1; i + 1 < N; ++i) {
            const double ref = 0.25 * h_in[i - 1] + 0.5 * h_in[i] + 0.25 * h_in[i + 1];
            EXPECT_DOUBLE_EQ(h_out[i], ref);
        }
    }
}
