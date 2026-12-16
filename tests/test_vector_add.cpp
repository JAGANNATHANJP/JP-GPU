/// @file test_vector_add.cpp
/// @brief End-to-end Level 1 functional verification of FP32 and FP64 vector_add kernels.

#include "architecture/gpu_architecture.hpp"
#include "memory/memory_space.hpp"
#include "simulator/functional_simulator.hpp"
#include "workloads/vector_add/vector_add.hpp"

#include <gtest/gtest.h>
#include <filesystem>
#include <stdexcept>
#include <vector>

using namespace jpgpu;
namespace fs = std::filesystem;

namespace {

fs::path find_config(const std::string& filename) {
    fs::path p = fs::path("config") / filename;
    if (!fs::exists(p)) {
        p = fs::path("..") / "config" / filename;
    }
    return p;
}

} // namespace

TEST(VectorAddTest, FP32MultiBlockWithTailBoundary) {
    const fs::path cfg_path = find_config("gpu_config_fast_sim.json");
    ASSERT_TRUE(fs::exists(cfg_path));
    GPUArchitecture gpu(cfg_path);
    FunctionalSimulator sim(gpu);

    constexpr uint32_t N = 1000;          // 8 blocks * 128 threads = 1024 (24 tail threads guarded)
    constexpr uint32_t block_size = 128;
    constexpr uint32_t grid_size = (N + block_size - 1u) / block_size;

    MemorySpace global_mem(1024 * 1024);
    const uint64_t d_a = global_mem.allocate(N * sizeof(float));
    const uint64_t d_b = global_mem.allocate(N * sizeof(float));
    const uint64_t d_c = global_mem.allocate(N * sizeof(float));

    std::vector<float> h_a(N), h_b(N), h_c(N, 0.0f);
    for (uint32_t i = 0; i < N; ++i) {
        h_a[i] = static_cast<float>(i) * 0.5f;
        h_b[i] = static_cast<float>(N - i) * 0.25f;
    }

    global_mem.copy_to_device(d_a, h_a.data(), N * sizeof(float));
    global_mem.copy_to_device(d_b, h_b.data(), N * sizeof(float));

    KernelLaunch launch;
    launch.name = "vector_add_f32";
    launch.grid_dim = Dim3{grid_size, 1, 1};
    launch.block_dim = Dim3{block_size, 1, 1};
    launch.regs_per_thread = 32;
    launch.program = workloads::build_vector_add_f32_program();
    launch.params = {d_a, d_b, d_c, N};

    const FunctionalStats stats = sim.run(launch, global_mem);
    EXPECT_EQ(stats.total_blocks, grid_size);
    EXPECT_EQ(stats.total_warps, grid_size * (block_size / 32u));
    EXPECT_EQ(stats.blocks_per_sm.size(), 8u);

    global_mem.copy_from_device(h_c.data(), d_c, N * sizeof(float));
    for (uint32_t i = 0; i < N; ++i) {
        EXPECT_FLOAT_EQ(h_c[i], h_a[i] + h_b[i]) << "Mismatch at index " << i;
    }
}

TEST(VectorAddTest, FP64MultiBlockWithTailBoundary) {
    const fs::path cfg_path = find_config("gpu_config.json");
    ASSERT_TRUE(fs::exists(cfg_path));
    GPUArchitecture gpu(cfg_path);
    FunctionalSimulator sim(gpu);

    constexpr uint32_t N = 500;           // 4 blocks * 128 threads = 512 (12 tail threads guarded)
    constexpr uint32_t block_size = 128;
    constexpr uint32_t grid_size = (N + block_size - 1u) / block_size;

    MemorySpace global_mem(1024 * 1024);
    const uint64_t d_a = global_mem.allocate(N * sizeof(double));
    const uint64_t d_b = global_mem.allocate(N * sizeof(double));
    const uint64_t d_c = global_mem.allocate(N * sizeof(double));

    std::vector<double> h_a(N), h_b(N), h_c(N, 0.0);
    for (uint32_t i = 0; i < N; ++i) {
        h_a[i] = static_cast<double>(i) * 1.125;
        h_b[i] = static_cast<double>(N - i) * -0.375;
    }

    global_mem.copy_to_device(d_a, h_a.data(), N * sizeof(double));
    global_mem.copy_to_device(d_b, h_b.data(), N * sizeof(double));

    KernelLaunch launch;
    launch.name = "vector_add_f64";
    launch.grid_dim = Dim3{grid_size, 1, 1};
    launch.block_dim = Dim3{block_size, 1, 1};
    launch.regs_per_thread = 32;
    launch.program = workloads::build_vector_add_f64_program();
    launch.params = {d_a, d_b, d_c, N};

    const FunctionalStats stats = sim.run(launch, global_mem);
    EXPECT_EQ(stats.total_blocks, grid_size);
    EXPECT_EQ(stats.blocks_per_sm.size(), 32u);

    global_mem.copy_from_device(h_c.data(), d_c, N * sizeof(double));
    for (uint32_t i = 0; i < N; ++i) {
        EXPECT_DOUBLE_EQ(h_c[i], h_a[i] + h_b[i]) << "Mismatch at index " << i;
    }
}

TEST(VectorAddTest, RejectsLaunchExceedingSMResources) {
    GPUConfig cfg;  // defaults: max_threads_per_thread_block = 512, registers_per_sm = 65536
    GPUArchitecture gpu(cfg);
    FunctionalSimulator sim(gpu);
    MemorySpace global_mem(4096);

    KernelLaunch too_many_threads;
    too_many_threads.block_dim = Dim3{1024, 1, 1};
    too_many_threads.program = {Instruction::make_exit()};
    EXPECT_THROW((void)sim.run(too_many_threads, global_mem), std::runtime_error);

    KernelLaunch too_many_regs;
    too_many_regs.block_dim = Dim3{512, 1, 1};
    too_many_regs.regs_per_thread = 200;  // 512 * 200 = 102,400 > 65,536
    too_many_regs.program = {Instruction::make_exit()};
    EXPECT_THROW((void)sim.run(too_many_regs, global_mem), std::runtime_error);
}
