/// @file test_stage1_memory.cpp
/// @brief Unit and integration tests for JP-HPC v2.0 Stage 1:
///        MSHR merging/backpressure, HBM open-page row-buffer DRAM, CacheHints,
///        cp.async double-buffered GEMM, and ncu-style stall accounting.

#include "architecture/gpu_architecture.hpp"
#include "compute/instruction.hpp"
#include "memory/cache.hpp"
#include "memory/memory_space.hpp"
#include "memory/memory_subsystem.hpp"
#include "simulator/cycle_simulator.hpp"
#include "simulator/functional_simulator.hpp"
#include "workloads/matrix_multiply/matrix_multiply.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <filesystem>
#include <vector>

using namespace jpgpu;

namespace {

std::filesystem::path repo_root() {
    return std::filesystem::path(__FILE__).parent_path().parent_path();
}

} // namespace

TEST(Stage1MemoryTests, ConfigV2LoadsAndV1DefaultsStayFrozen) {
    const GPUConfig v1 = GPUConfig::load_from_file(repo_root() / "config/gpu_config.json");
    EXPECT_FALSE(v1.l1_cache.mshr_enabled);
    EXPECT_FALSE(v1.l2_cache.mshr_enabled);
    EXPECT_FALSE(v1.global_memory.row_buffer_enabled);

    const GPUConfig v2 = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    EXPECT_EQ(v2.version, "2.0");
    EXPECT_TRUE(v2.l1_cache.mshr_enabled);
    EXPECT_EQ(v2.l1_cache.mshr_entries, 32u);
    EXPECT_TRUE(v2.l2_cache.mshr_enabled);
    EXPECT_EQ(v2.l2_cache.mshr_entries_per_partition, 64u);
    EXPECT_TRUE(v2.global_memory.row_buffer_enabled);

    const double dram_gbps =
        static_cast<double>(v2.global_memory.num_memory_controllers) *
        (static_cast<double>(v2.global_memory.memory_bus_width_bits) / 8.0) *
        static_cast<double>(v2.global_memory.transfers_per_clock) *
        static_cast<double>(v2.clock.memory_clock_mhz) / 1000.0;
    EXPECT_NEAR(dram_gbps, 1024.0, 1e-6);
}

TEST(Stage1MemoryTests, MshrSecondaryMergeAndFullBackpressure) {
    GPUConfig cfg = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    cfg.l1_cache.mshr_entries = 2;
    cfg.global_memory.row_buffer_enabled = false;
    cfg.global_memory.dram_latency_cycles = 200;

    SetAssociativeCache l1(cfg.l1_cache.size_kb, cfg.l1_cache.line_size_bytes,
                           cfg.l1_cache.associativity, cfg.l1_cache.write_policy);
    MemorySubsystem mem(cfg);

    // 1. Primary miss on line 0x0000 -> 1 DRAM request.
    const auto r1 = mem.try_access_global_warp(l1, 0, {0x0000}, 4, false, 10, CacheHint::CA);
    ASSERT_TRUE(r1.accepted);
    EXPECT_GT(r1.latency_cycles, 200u);
    EXPECT_EQ(mem.stats().dram_requests, 1u);

    // 2. Secondary miss on same line while in flight -> merges, NO duplicate DRAM request.
    const auto r2 = mem.try_access_global_warp(l1, 0, {0x0004}, 4, false, 12, CacheHint::CA);
    ASSERT_TRUE(r2.accepted);
    EXPECT_EQ(12u + r2.latency_cycles, 10u + r1.latency_cycles);
    EXPECT_EQ(mem.stats().dram_requests, 1u);
    EXPECT_EQ(mem.stats().l1_mshr_merges, 1u);

    // 3. Second distinct miss fills the 2-entry L1 MSHR table.
    const auto r3 = mem.try_access_global_warp(l1, 0, {0x1000}, 4, false, 13, CacheHint::CA);
    ASSERT_TRUE(r3.accepted);
    EXPECT_EQ(mem.stats().dram_requests, 2u);

    // 4. Third distinct miss while table full -> rejected with ZERO state mutation.
    const uint64_t misses_before = mem.stats().l1_misses;
    const uint64_t tx_before = mem.stats().global_transactions;
    const auto r4 = mem.try_access_global_warp(l1, 0, {0x2000}, 4, false, 14, CacheHint::CA);
    EXPECT_FALSE(r4.accepted);
    EXPECT_TRUE(r4.mshr_full);
    EXPECT_EQ(mem.stats().l1_mshr_full_stalls, 1u);
    EXPECT_EQ(mem.stats().l1_misses, misses_before);
    EXPECT_EQ(mem.stats().global_transactions, tx_before);
    EXPECT_EQ(mem.stats().dram_requests, 2u);

    // 5. After primary miss returns, MSHR frees and third miss succeeds.
    const auto r5 = mem.try_access_global_warp(
        l1, 0, {0x2000}, 4, false, 10u + r1.latency_cycles, CacheHint::CA);
    EXPECT_TRUE(r5.accepted);
    EXPECT_EQ(mem.stats().dram_requests, 3u);
}

TEST(Stage1MemoryTests, HbmRowBufferEmptyHitConflictAndRwTurnaround) {
    GPUConfig cfg = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    cfg.l1_cache.mshr_enabled = false;
    cfg.l2_cache.mshr_enabled = false;
    cfg.global_memory.num_memory_controllers = 1;
    cfg.l2_cache.num_partitions = 1;
    cfg.global_memory.banks_per_mc = 4;
    cfg.global_memory.row_size_bytes = 2048;

    SetAssociativeCache l1(cfg.l1_cache.size_kb, cfg.l1_cache.line_size_bytes,
                           cfg.l1_cache.associativity, cfg.l1_cache.write_policy);
    MemorySubsystem mem(cfg);

    // Empty row (cold bank 0, row 0): base(156) + tRCD(22) + tCAS(22) = 200 (+ xbar/L2/bus).
    const uint32_t lat_empty = mem.access_global_warp(l1, {0x0000}, 4, false, 0, 0, CacheHint::CG);
    EXPECT_EQ(mem.stats().dram_row_empty, 1u);

    // Row hit (same bank 0, same 2 KiB row, different 128 B line): base + tCAS = 178.
    const uint32_t lat_hit = mem.access_global_warp(l1, {0x0080}, 4, false, 1000, 0, CacheHint::CG);
    EXPECT_EQ(mem.stats().dram_row_hits, 1u);
    EXPECT_EQ(lat_empty - lat_hit, cfg.global_memory.t_rcd_cycles);

    // Row conflict (same bank 0, different row: stride = banks * row_size = 4 * 2048 = 8192 = 0x2000).
    const uint32_t lat_miss = mem.access_global_warp(l1, {0x2000}, 4, false, 2000, 0, CacheHint::CG);
    EXPECT_EQ(mem.stats().dram_row_misses, 1u);
    EXPECT_EQ(lat_miss - lat_empty, cfg.global_memory.t_rp_cycles);

    // Verify RW turnaround fires when a dirty L1 eviction writes back to DRAM after reads.
    // Force L1+L2 eviction on single set by creating a tiny cache config.
    GPUConfig tiny = cfg;
    tiny.l1_cache.size_kb = 1;
    tiny.l1_cache.line_size_bytes = 128;
    tiny.l1_cache.associativity = 1; // 8 sets -> stride 1024 aliases
    tiny.l2_cache.size_kb = 1;
    tiny.l2_cache.line_size_bytes = 128;
    tiny.l2_cache.associativity = 1; // 8 sets -> stride 1024 aliases
    SetAssociativeCache tiny_l1(1, 128, 1, "write_back");
    MemorySubsystem tiny_mem(tiny);
    (void)tiny_mem.access_global_warp(tiny_l1, {0x0000}, 4, true, 0, 0, CacheHint::CA);   // dirty fill
    (void)tiny_mem.access_global_warp(tiny_l1, {0x0400}, 4, false, 1000, 0, CacheHint::CA); // evicts dirty L1 -> L2 wb
    EXPECT_GE(tiny_mem.stats().l2_wb_hits + tiny_mem.stats().l2_wb_misses, 1u);
    (void)tiny_mem.access_global_warp(tiny_l1, {0x0800}, 4, false, 2000, 0, CacheHint::CA); // evicts dirty L2 -> DRAM write
    EXPECT_GE(tiny_mem.stats().dram_rw_turnarounds, 1u);
}

TEST(Stage1MemoryTests, CacheHintsBypassL1AndMarkL2EvictFirst) {
    GPUConfig cfg = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    cfg.l1_cache.mshr_enabled = false;
    cfg.l2_cache.mshr_enabled = false;

    SetAssociativeCache l1(cfg.l1_cache.size_kb, cfg.l1_cache.line_size_bytes,
                           cfg.l1_cache.associativity, cfg.l1_cache.write_policy);
    MemorySubsystem mem(cfg);

    (void)mem.access_global_warp(l1, {0x0000}, 4, false, 0, 0, CacheHint::CG);
    EXPECT_FALSE(l1.contains(0x0000));
    EXPECT_TRUE(mem.l2().num_partitions() >= 1);

    // CS: 1-way tiny L2 set check — insert A normal, then B evict_first, verify B evicts before A.
    SetAssociativeCache cache(1, 128, 2, "write_back"); // 4 sets, 2 ways
    (void)cache.access(0x0000, false, /*evict_first=*/false); // set 0, way 0 (normal tick=1)
    (void)cache.access(0x0200, false, /*evict_first=*/true);  // set 0, way 1 (evict_first=0)
    (void)cache.access(0x0400, false, /*evict_first=*/false); // must evict 0x0200, keeping 0x0000!
    EXPECT_TRUE(cache.contains(0x0000));
    EXPECT_FALSE(cache.contains(0x0200));
    EXPECT_TRUE(cache.contains(0x0400));
}

TEST(Stage1MemoryTests, CpAsyncInstructionValidationAndDoubleBufferedGemm) {
    // Reject odd register pair for cp.async global addr
    Instruction bad = Instruction::make_cp_async_f32(1, 4);
    EXPECT_THROW(bad.validate(64), std::runtime_error);
    Instruction good = Instruction::make_cp_async_f32(2, 4);
    EXPECT_NO_THROW(good.validate(64));
    EXPECT_TRUE(good.written_registers().empty());
    EXPECT_EQ(good.read_registers().size(), 3u); // R2, R3, R4

    const GPUConfig cfg_v2 = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    const GPUArchitecture arch(cfg_v2);

    for (uint32_t N : {32u, 64u}) {
        constexpr uint32_t TILE = 16;
        const uint32_t grid = N / TILE;

        MemorySpace mem_func(8 * 1024 * 1024);
        const uint64_t d_a = mem_func.allocate(N * N * sizeof(float));
        const uint64_t d_b = mem_func.allocate(N * N * sizeof(float));
        const uint64_t d_c = mem_func.allocate(N * N * sizeof(float));

        std::vector<float> a(N * N), b(N * N), ref(N * N, 0.0f);
        for (uint32_t i = 0; i < N * N; ++i) {
            a[i] = static_cast<float>((i % 7) + 1) * 0.25f;
            b[i] = static_cast<float>((i % 5) + 1) * 0.5f;
        }
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t c = 0; c < N; ++c) {
                float sum = 0.0f;
                for (uint32_t k = 0; k < N; ++k) {
                    sum += a[r * N + k] * b[k * N + c];
                }
                ref[r * N + c] = sum;
            }
        }
        mem_func.copy_to_device(d_a, a.data(), a.size() * sizeof(float));
        mem_func.copy_to_device(d_b, b.data(), b.size() * sizeof(float));

        MemorySpace mem_cyc = mem_func;
        KernelLaunch launch{"gemm_async_tiled_f32",
                            Dim3{grid, grid, 1},
                            Dim3{TILE, TILE, 1},
                            40,
                            4u * TILE * TILE * sizeof(float),
                            workloads::build_gemm_async_tiled_f32_program(TILE, false, CacheHint::CG),
                            {d_a, d_b, d_c, N}};

        FunctionalSimulator fsim(arch);
        (void)fsim.run(launch, mem_func);

        CycleSimulator csim(arch);
        const CycleStats stats = csim.run(launch, mem_cyc);

        std::vector<float> out_f(N * N), out_c(N * N);
        mem_func.copy_from_device(out_f.data(), d_c, out_f.size() * sizeof(float));
        mem_cyc.copy_from_device(out_c.data(), d_c, out_c.size() * sizeof(float));

        for (uint32_t i = 0; i < N * N; ++i) {
            EXPECT_NEAR(out_f[i], ref[i], 1e-3f) << "N=" << N << " idx=" << i;
            EXPECT_NEAR(out_c[i], ref[i], 1e-3f) << "N=" << N << " idx=" << i;
        }

        // ncu-style stall invariant: total dep stalls == long + short scoreboard stalls.
        EXPECT_EQ(stats.stall_data_dependency,
                  stats.stall_long_scoreboard + stats.stall_short_scoreboard);
        EXPECT_GT(stats.stall_long_scoreboard, 0u);
    }
}
