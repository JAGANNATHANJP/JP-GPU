/// @file test_memory_timing.cpp
/// @brief Unit and integration tests for coalescing, bank conflicts, caches, and DDR timing.

#include "architecture/gpu_architecture.hpp"
#include "memory/cache.hpp"
#include "memory/memory_analysis.hpp"
#include "memory/memory_space.hpp"
#include "simulator/cycle_simulator.hpp"
#include "workloads/vector_add/vector_add.hpp"

#include <gtest/gtest.h>
#include <vector>

using namespace jpgpu;

TEST(MemoryAnalysisTest, CoalescingMatchesHandCalculations) {
    // float A[tid] -> 4 tx, 128 B, 100%
    std::vector<uint64_t> stride1(32), stride2(32), stride8(32), shifted(32), f64_s2(32);
    for (uint32_t tid = 0; tid < 32; ++tid) {
        stride1[tid] = static_cast<uint64_t>(tid) * 4u;
        stride2[tid] = static_cast<uint64_t>(tid) * 8u;
        stride8[tid] = static_cast<uint64_t>(tid) * 32u;
        shifted[tid] = static_cast<uint64_t>(tid + 1u) * 4u;
        f64_s2[tid]  = static_cast<uint64_t>(tid) * 16u;
    }

    auto r1 = coalesce_transactions(stride1, 4, 32, true);
    EXPECT_EQ(r1.num_transactions, 4u);
    EXPECT_EQ(r1.transferred_bytes, 128u);
    EXPECT_DOUBLE_EQ(r1.efficiency_pct(), 100.0);

    auto r2 = coalesce_transactions(stride2, 4, 32, true);
    EXPECT_EQ(r2.num_transactions, 8u);
    EXPECT_EQ(r2.transferred_bytes, 256u);
    EXPECT_DOUBLE_EQ(r2.efficiency_pct(), 50.0);

    auto r8 = coalesce_transactions(stride8, 4, 32, true);
    EXPECT_EQ(r8.num_transactions, 32u);
    EXPECT_EQ(r8.transferred_bytes, 1024u);
    EXPECT_DOUBLE_EQ(r8.efficiency_pct(), 12.5);

    auto rshift = coalesce_transactions(shifted, 4, 32, true);
    EXPECT_EQ(rshift.num_transactions, 5u);
    EXPECT_EQ(rshift.transferred_bytes, 160u);
    EXPECT_DOUBLE_EQ(rshift.efficiency_pct(), 80.0);

    auto rf64 = coalesce_transactions(f64_s2, 8, 32, true);
    EXPECT_EQ(rf64.num_transactions, 16u);
    EXPECT_EQ(rf64.transferred_bytes, 512u);
    EXPECT_DOUBLE_EQ(rf64.efficiency_pct(), 50.0);

    // Coalescing disabled -> 32 separate transactions even for stride 1
    auto r_off = coalesce_transactions(stride1, 4, 32, false);
    EXPECT_EQ(r_off.num_transactions, 32u);
}

TEST(MemoryAnalysisTest, SharedMemoryBankConflictsMatchHandCalculations) {
    std::vector<uint64_t> s1(32), s4(32), s8(32), s32(32), s33(32), bcast(32);
    for (uint32_t tid = 0; tid < 32; ++tid) {
        s1[tid]    = static_cast<uint64_t>(tid) * 4u;
        s4[tid]    = static_cast<uint64_t>(tid) * 16u;
        s8[tid]    = static_cast<uint64_t>(tid) * 32u;
        s32[tid]   = static_cast<uint64_t>(tid) * 128u;
        s33[tid]   = static_cast<uint64_t>(tid) * 132u;  // padded tile[32][33]
        bcast[tid] = 20u;                                // sdata[5]
    }

    auto b1 = analyze_shared_bank_conflicts(s1, 4, 32, 4, 1, 1);
    EXPECT_EQ(b1.conflict_degree, 1u);
    EXPECT_EQ(b1.latency_cycles, 1u);

    auto b4 = analyze_shared_bank_conflicts(s4, 4, 32, 4, 1, 1);
    EXPECT_EQ(b4.conflict_degree, 4u);
    EXPECT_EQ(b4.latency_cycles, 4u);

    auto b8 = analyze_shared_bank_conflicts(s8, 4, 32, 4, 1, 1);
    EXPECT_EQ(b8.conflict_degree, 8u);
    EXPECT_EQ(b8.latency_cycles, 8u);

    auto b32 = analyze_shared_bank_conflicts(s32, 4, 32, 4, 1, 1);
    EXPECT_EQ(b32.conflict_degree, 32u);
    EXPECT_EQ(b32.latency_cycles, 32u);

    auto b33 = analyze_shared_bank_conflicts(s33, 4, 32, 4, 1, 1);
    EXPECT_EQ(b33.conflict_degree, 1u);
    EXPECT_EQ(b33.latency_cycles, 1u);

    auto bb = analyze_shared_bank_conflicts(bcast, 4, 32, 4, 1, 1);
    EXPECT_EQ(bb.conflict_degree, 1u);
    EXPECT_EQ(bb.latency_cycles, 1u);
}

TEST(CacheTest, BitSplittingAndConflictMiss) {
    // JP-HPC v1.0 L1: 128 KB, 128 B line, 8-way -> 128 sets (b=7, s=7)
    SetAssociativeCache l1(128, 128, 8, "write_back");
    EXPECT_EQ(l1.num_sets(), 128u);
    EXPECT_EQ(l1.offset_bits(), 7u);
    EXPECT_EQ(l1.index_bits(), 7u);

    EXPECT_EQ(l1.set_index(0), 0u);
    EXPECT_EQ(l1.tag(0), 0u);

    EXPECT_EQ(l1.set_index(16384), 0u);
    EXPECT_EQ(l1.tag(16384), 1u);

    EXPECT_EQ(l1.offset(16520), 8u);
    EXPECT_EQ(l1.set_index(16520), 1u);
    EXPECT_EQ(l1.tag(16520), 1u);

    EXPECT_EQ(l1.set_index(16640), 2u);
    EXPECT_EQ(l1.tag(16640), 1u);

    EXPECT_EQ(l1.set_index(32768), 0u);
    EXPECT_EQ(l1.tag(32768), 2u);

    // Fill all 8 ways of Set 0 with 16 KB stride, then access a 9th line -> evicts addr 0 (LRU)
    for (uint64_t i = 0; i < 8; ++i) {
        EXPECT_FALSE(l1.access(i * 16384ULL, false).hit);
    }
    EXPECT_TRUE(l1.access(0ULL, false).hit);  // refreshes addr 0; LRU is now 16384
    EXPECT_FALSE(l1.access(8ULL * 16384ULL, false).hit);  // evicts 16384
    EXPECT_TRUE(l1.access(0ULL, false).hit);
    EXPECT_FALSE(l1.access(16384ULL, false).hit);  // conflict miss despite 127 empty sets

    // JP-HPC v1.0 L2: 8192 KB, 128 B line, 16-way, 8 partitions -> 512 sets/part (b=7, s=9)
    L2CacheConfig l2_cfg;
    l2_cfg.size_kb = 8192;
    l2_cfg.line_size_bytes = 128;
    l2_cfg.associativity = 16;
    l2_cfg.num_partitions = 8;
    PartitionedL2Cache l2(l2_cfg);
    EXPECT_EQ(l2.num_partitions(), 8u);
    EXPECT_EQ(l2.partition_of(0), 0u);
    EXPECT_EQ(l2.partition_of(128), 1u);
    EXPECT_EQ(l2.partition_of(128 * 8), 0u);
}

TEST(MemoryTimingIntegrationTest, VectorAddColdStreamingHasFullCoalescingAndZeroFakeHits) {
    GPUConfig cfg;
    GPUArchitecture gpu(cfg);
    CycleSimulator sim(gpu);  // detailed memory subsystem enabled by default

    constexpr uint32_t N = 1024;
    MemorySpace global_mem(1024 * 1024);
    const uint64_t d_a = global_mem.allocate(N * sizeof(float));
    const uint64_t d_b = global_mem.allocate(N * sizeof(float));
    const uint64_t d_c = global_mem.allocate(N * sizeof(float));

    std::vector<float> h_a(N, 1.0f), h_b(N, 2.0f), h_c(N, 0.0f);
    global_mem.copy_to_device(d_a, h_a.data(), N * sizeof(float));
    global_mem.copy_to_device(d_b, h_b.data(), N * sizeof(float));

    KernelLaunch launch;
    launch.grid_dim = Dim3{8, 1, 1};
    launch.block_dim = Dim3{128, 1, 1};
    launch.regs_per_thread = 32;
    launch.program = workloads::build_vector_add_f32_program();
    launch.params = {d_a, d_b, d_c, N};

    const CycleStats stats = sim.run(launch, global_mem);
    EXPECT_DOUBLE_EQ(stats.coalescing_efficiency_pct, 100.0);
    EXPECT_EQ(stats.l1_hits, 0u);
    EXPECT_EQ(stats.l2_hits, 0u);
    EXPECT_GT(stats.dram_bytes_transferred, 0u);
    EXPECT_GT(stats.effective_dram_bw_gbps, 0.0);

    // Verify exact data output
    global_mem.copy_from_device(h_c.data(), d_c, N * sizeof(float));
    for (uint32_t i = 0; i < N; ++i) {
        EXPECT_FLOAT_EQ(h_c[i], 3.0f);
    }
}

TEST(MemoryTimingIntegrationTest, CoalescedVsStridedAndSharedMemoryPadding) {
    GPUConfig cfg;
    cfg.compute.num_gpcs = 1;
    cfg.compute.tpcs_per_gpc = 1;
    cfg.compute.sms_per_tpc = 1;
    cfg.compute.num_compute_units = 1;
    GPUArchitecture gpu(cfg);
    CycleSimulator sim(gpu);

    // 1. Coalesced A[tid] vs strided A[8*tid] (single warp of 32 threads)
    auto make_load_kernel = [](uint32_t stride_bytes) {
        return std::vector<Instruction>{
            Instruction::make_mov_sr(0, SpecialReg::ThreadIdxX),
            Instruction::make_ld_param_u64(2, 0),
            Instruction::make_addr_add_u32(4, 2, 0, stride_bytes),
            Instruction::make_load(Opcode::LD_GLOBAL_F32, 6, 4),
            Instruction::make_exit()
        };
    };

    MemorySpace global_mem(1024 * 1024);
    const uint64_t arr = global_mem.allocate(32 * 32);

    KernelLaunch coal_launch;
    coal_launch.grid_dim = Dim3{1, 1, 1};
    coal_launch.block_dim = Dim3{32, 1, 1};
    coal_launch.regs_per_thread = 16;
    coal_launch.params = {arr};
    coal_launch.program = make_load_kernel(4);  // A[tid]

    KernelLaunch stride_launch = coal_launch;
    stride_launch.program = make_load_kernel(32);  // A[8*tid]

    const CycleStats coal_stats = sim.run(coal_launch, global_mem);
    const CycleStats stride_stats = sim.run(stride_launch, global_mem);
    EXPECT_DOUBLE_EQ(coal_stats.coalescing_efficiency_pct, 100.0);
    EXPECT_DOUBLE_EQ(stride_stats.coalescing_efficiency_pct, 12.5);
    EXPECT_EQ(stride_stats.dram_bytes_transferred, coal_stats.dram_bytes_transferred * 8u);
    EXPECT_GT(stride_stats.total_cycles, coal_stats.total_cycles);

    // 2. Shared memory column access: unpadded stride 32 (128 B) vs padded stride 33 (132 B)
    auto make_shared_kernel = [](uint32_t stride_bytes) {
        return std::vector<Instruction>{
            Instruction::make_mov_sr(0, SpecialReg::ThreadIdxX),
            Instruction::make_mov_imm_u32(1, stride_bytes),
            Instruction::make_alu3(Opcode::IMUL, 2, 0, 1),
            Instruction::make_load(Opcode::LD_SHARED_F32, 3, 2),
            Instruction::make_alu3(Opcode::FADD, 4, 3, 3),  // depends on load latency
            Instruction::make_exit()
        };
    };

    KernelLaunch unpadded = coal_launch;
    unpadded.shared_mem_bytes = 32 * 33 * 4;
    unpadded.program = make_shared_kernel(128);

    KernelLaunch padded = unpadded;
    padded.program = make_shared_kernel(132);

    const CycleStats unpadded_stats = sim.run(unpadded, global_mem);
    const CycleStats padded_stats = sim.run(padded, global_mem);
    EXPECT_EQ(unpadded_stats.shared_mem_bank_conflicts, 1u);
    EXPECT_EQ(unpadded_stats.shared_mem_conflict_cycles, 31u);
    EXPECT_EQ(padded_stats.shared_mem_bank_conflicts, 0u);
    EXPECT_EQ(padded_stats.shared_mem_conflict_cycles, 0u);
    EXPECT_LT(padded_stats.total_cycles, unpadded_stats.total_cycles);
}
