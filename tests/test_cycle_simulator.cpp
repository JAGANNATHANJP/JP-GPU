/// @file test_cycle_simulator.cpp
/// @brief Level 2 cycle-level simulation verification and controlled experiments.

#include "architecture/gpu_architecture.hpp"
#include "memory/memory_space.hpp"
#include "simulator/cycle_simulator.hpp"
#include "workloads/vector_add/vector_add.hpp"

#include <gtest/gtest.h>
#include <filesystem>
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

TEST(CycleSimulatorTest, PipePortContentionMatchesAnalyticalModel) {
    GPUConfig cfg;
    cfg.compute.num_gpcs = 1;
    cfg.compute.tpcs_per_gpc = 1;
    cfg.compute.sms_per_tpc = 1;
    cfg.compute.num_compute_units = 1;
    cfg.compute.warp_schedulers_per_sm = 4;
    cfg.compute.fp32_lanes_per_sm = 64;  // 2 FP32 ports (II=1)
    cfg.compute.fp64_lanes_per_sm = 32;  // 1 FP64 port  (II=1)
    GPUArchitecture gpu(cfg);
    CycleSimulator sim(gpu);

    MemorySpace mem(4096);

    // 4 warps (128 threads), 1 per sub-core scheduler, each issuing 1 DADD then EXIT
    KernelLaunch fp64_launch;
    fp64_launch.name = "fp64_port_contention";
    fp64_launch.grid_dim = Dim3{1, 1, 1};
    fp64_launch.block_dim = Dim3{128, 1, 1};
    fp64_launch.regs_per_thread = 16;
    fp64_launch.program = {
        Instruction::make_alu3(Opcode::DADD, 0, 2, 4),
        Instruction::make_exit()
    };

    const CycleStats fp64_stats = sim.run(fp64_launch, mem);
    EXPECT_EQ(fp64_stats.pipe_accepted_fp64, 4u);
    EXPECT_EQ(fp64_stats.fp64_ops, 4u * 32u);
    // 1st cycle: 1 enters, 3 stall; 2nd: 1 enters, 2 stall; 3rd: 1 enters, 1 stall -> 6 total
    EXPECT_EQ(fp64_stats.stall_pipe_structural, 6u);

    // Compare against FADD with 2 FP32 ports: 1st cycle 2 enter, 2 stall; 2nd cycle 2 enter -> 2 total
    KernelLaunch fp32_launch = fp64_launch;
    fp32_launch.name = "fp32_port_contention";
    fp32_launch.program = {
        Instruction::make_alu3(Opcode::FADD, 0, 1, 2),
        Instruction::make_exit()
    };

    const CycleStats fp32_stats = sim.run(fp32_launch, mem);
    EXPECT_EQ(fp32_stats.pipe_accepted_fp32, 4u);
    EXPECT_EQ(fp32_stats.fp32_ops, 4u * 32u);
    EXPECT_EQ(fp32_stats.stall_pipe_structural, 2u);
}

TEST(CycleSimulatorTest, VectorAddFP32AndFP64ProduceExactOutputsAndCounters) {
    // 1. FP32 on fast-sim 8-SM preset
    {
        const fs::path cfg_path = find_config("gpu_config_fast_sim.json");
        ASSERT_TRUE(fs::exists(cfg_path));
        GPUArchitecture gpu(cfg_path);
        CycleSimulator sim(gpu);

        constexpr uint32_t N = 1000;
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
        launch.name = "vector_add_f32_cycle";
        launch.grid_dim = Dim3{grid_size, 1, 1};
        launch.block_dim = Dim3{block_size, 1, 1};
        launch.regs_per_thread = 32;
        launch.program = workloads::build_vector_add_f32_program();
        launch.params = {d_a, d_b, d_c, N};

        const CycleStats stats = sim.run(launch, global_mem);
        EXPECT_EQ(stats.total_blocks, grid_size);
        EXPECT_EQ(stats.fp32_ops, N);  // exact active threads only (24 tail threads masked off)
        EXPECT_GT(stats.total_cycles, 200u);
        EXPECT_GT(stats.ipc, 0.0);
        EXPECT_GT(stats.simulated_time_us, 0.0);
        EXPECT_GT(stats.stall_data_dependency, 0u);

        global_mem.copy_from_device(h_c.data(), d_c, N * sizeof(float));
        for (uint32_t i = 0; i < N; ++i) {
            EXPECT_FLOAT_EQ(h_c[i], h_a[i] + h_b[i]);
        }
    }

    // 2. FP64 on JP-HPC v1.0 32-SM reference config
    {
        const fs::path cfg_path = find_config("gpu_config.json");
        ASSERT_TRUE(fs::exists(cfg_path));
        GPUArchitecture gpu(cfg_path);
        CycleSimulator sim(gpu);

        constexpr uint32_t N = 500;
        constexpr uint32_t block_size = 128;
        constexpr uint32_t grid_size = (N + block_size - 1u) / block_size;

        MemorySpace global_mem(1024 * 1024);
        const uint64_t d_a = global_mem.allocate(N * sizeof(double));
        const uint64_t d_b = global_mem.allocate(N * sizeof(double));
        const uint64_t d_c = global_mem.allocate(N * sizeof(double));

        std::vector<double> h_a(N), h_b(N), h_c(N, 0.0);
        for (uint32_t i = 0; i < N; ++i) {
            h_a[i] = static_cast<double>(i) * 1.25;
            h_b[i] = static_cast<double>(N - i) * -0.5;
        }
        global_mem.copy_to_device(d_a, h_a.data(), N * sizeof(double));
        global_mem.copy_to_device(d_b, h_b.data(), N * sizeof(double));

        KernelLaunch launch;
        launch.name = "vector_add_f64_cycle";
        launch.grid_dim = Dim3{grid_size, 1, 1};
        launch.block_dim = Dim3{block_size, 1, 1};
        launch.regs_per_thread = 32;
        launch.program = workloads::build_vector_add_f64_program();
        launch.params = {d_a, d_b, d_c, N};

        const CycleStats stats = sim.run(launch, global_mem);
        EXPECT_EQ(stats.total_blocks, grid_size);
        EXPECT_EQ(stats.fp64_ops, N);
        EXPECT_GT(stats.total_cycles, 200u);

        global_mem.copy_from_device(h_c.data(), d_c, N * sizeof(double));
        for (uint32_t i = 0; i < N; ++i) {
            EXPECT_DOUBLE_EQ(h_c[i], h_a[i] + h_b[i]);
        }
    }
}

TEST(CycleSimulatorTest, SingleVariableExperimentMemoryLatencyAndPolicies) {
    GPUConfig cfg;
    cfg.compute.num_gpcs = 1;
    cfg.compute.tpcs_per_gpc = 1;
    cfg.compute.sms_per_tpc = 1;
    cfg.compute.num_compute_units = 1;

    constexpr uint32_t N = 256;
    MemorySpace mem(256 * 1024);
    const uint64_t d_a = mem.allocate(N * sizeof(float));
    const uint64_t d_b = mem.allocate(N * sizeof(float));
    const uint64_t d_c = mem.allocate(N * sizeof(float));

    std::vector<float> h_a(N, 1.5f), h_b(N, 2.5f);
    mem.copy_to_device(d_a, h_a.data(), N * sizeof(float));
    mem.copy_to_device(d_b, h_b.data(), N * sizeof(float));

    KernelLaunch launch;
    launch.grid_dim = Dim3{2, 1, 1};
    launch.block_dim = Dim3{128, 1, 1};
    launch.regs_per_thread = 32;
    launch.program = workloads::build_vector_add_f32_program();
    launch.params = {d_a, d_b, d_c, N};

    // High global memory latency (200 cycles) vs low (20 cycles)
    PipelineLatencies slow_mem = PipelineLatencies::from_config(cfg);
    slow_mem.global_mem_cycles = 200;
    PipelineLatencies fast_mem = slow_mem;
    fast_mem.global_mem_cycles = 20;

    const CycleStats slow_stats = CycleSimulator(GPUArchitecture(cfg), slow_mem).run(launch, mem);
    const CycleStats fast_stats = CycleSimulator(GPUArchitecture(cfg), fast_mem).run(launch, mem);
    EXPECT_LT(fast_stats.total_cycles, slow_stats.total_cycles);
    EXPECT_LT(fast_stats.stall_data_dependency, slow_stats.stall_data_dependency);

    // Verify greedy and two_level also execute cleanly with exact results
    for (const char* pol : {"round_robin", "greedy", "two_level"}) {
        cfg.scheduler.policy = pol;
        std::vector<float> zero(N, 0.0f);
        mem.copy_to_device(d_c, zero.data(), N * sizeof(float));
        const CycleStats s = CycleSimulator(GPUArchitecture(cfg)).run(launch, mem);
        EXPECT_GT(s.total_cycles, 0u);
        std::vector<float> h_c(N, 0.0f);
        mem.copy_from_device(h_c.data(), d_c, N * sizeof(float));
        for (uint32_t i = 0; i < N; ++i) {
            EXPECT_FLOAT_EQ(h_c[i], 4.0f);
        }
    }
}
