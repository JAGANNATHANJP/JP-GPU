/// @file test_stage2_sm_graph.cpp
/// @brief Unit and integration tests for JP-HPC v2.0 Stage 2:
///        unified L1/SMEM carveouts, register-file bank conflicts, warp shuffle,
///        L2-serialized atomics, SHFL reduction, and CSR BFS/PageRank/SSSP.

#include "architecture/gpu_architecture.hpp"
#include "compute/instruction.hpp"
#include "compute/sm_core.hpp"
#include "compute/warp.hpp"
#include "memory/cache.hpp"
#include "memory/memory_space.hpp"
#include "memory/memory_subsystem.hpp"
#include "simulator/cycle_simulator.hpp"
#include "simulator/functional_simulator.hpp"
#include "workloads/graph_analytics/graph_workloads.hpp"
#include "workloads/reduction/reduction.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

using namespace jpgpu;

namespace {

std::filesystem::path repo_root() {
    return std::filesystem::path(__FILE__).parent_path().parent_path();
}

} // namespace

TEST(Stage2Tests, UnifiedSramCarveoutValidation) {
    GPUConfig v2 = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    EXPECT_TRUE(v2.l1_cache.unified_l1_shared_enabled);
    EXPECT_EQ(v2.l1_cache.unified_sram_size_kb, 256u);
    EXPECT_EQ(v2.l1_cache.size_kb + v2.shared_memory.size_kb, 256u);

    // Invalid carveout: 192 KB L1 + 128 KB SMEM = 320 KB != 256 KB
    v2.l1_cache.size_kb = 192;
    EXPECT_THROW(v2.validate(), std::runtime_error);
}

TEST(Stage2Tests, RegFileBankConflictAndBroadcastDedupe) {
    GPUConfig cfg = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    cfg.register_file.num_banks = 4;
    cfg.register_file.bank_access_latency_cycles = 1;
    cfg.register_file.bank_conflicts_enabled = true;

    auto run_prog = [&](const std::vector<Instruction>& prog, bool enable_bc) -> CycleStats {
        GPUConfig c = cfg;
        c.register_file.bank_conflicts_enabled = enable_bc;
        const GPUArchitecture arch(c);
        MemorySpace mem(64 * 1024);
        KernelLaunch launch{"rf_bc", Dim3{1, 1, 1}, Dim3{32, 1, 1}, 16, 0, prog, {}};
        CycleSimulator sim(arch);
        return sim.run(launch, mem);
    };

    // R0, R4, R8 all map to bank 0 (num_banks=4) -> 3-way conflict (+2 cycles).
    const std::vector<Instruction> conflict_prog = {
        Instruction::make_mov_imm_f32(0, 1.0f),
        Instruction::make_mov_imm_f32(4, 2.0f),
        Instruction::make_mov_imm_f32(8, 3.0f),
        Instruction::make_alu4(Opcode::FFMA, 1, 0, 4, 8),
        Instruction::make_exit()
    };
    const CycleStats s_on = run_prog(conflict_prog, true);
    const CycleStats s_off = run_prog(conflict_prog, false);
    EXPECT_EQ(s_on.reg_bank_conflicts, 1u);
    EXPECT_EQ(s_on.reg_bank_conflict_cycles, 2u);
    EXPECT_EQ(s_off.reg_bank_conflicts, 0u);
    EXPECT_EQ(s_off.reg_bank_conflict_cycles, 0u);

    // Same-register broadcast (R0, R0, R0) deduplicates -> 0 bank conflicts.
    const std::vector<Instruction> bcast_prog = {
        Instruction::make_mov_imm_f32(0, 2.0f),
        Instruction::make_alu4(Opcode::FFMA, 1, 0, 0, 0),
        Instruction::make_exit()
    };
    const CycleStats s_bcast = run_prog(bcast_prog, true);
    EXPECT_EQ(s_bcast.reg_bank_conflicts, 0u);
}

TEST(Stage2Tests, ShflDownAndXorSnapshotSafety) {
    std::vector<Dim3> coords(32);
    for (uint32_t i = 0; i < 32; ++i) {
        coords[i] = Dim3{i, 0, 0};
    }
    Warp w(0, 32, 16, Dim3{0, 0, 0}, Dim3{32, 1, 1}, Dim3{1, 1, 1}, coords, 0xFFFFFFFFULL);
    for (uint32_t lane = 0; lane < 32; ++lane) {
        w.write_f32(lane, 0, static_cast<float>(lane));
    }
    MemorySpace gmem(4096), smem(4096);
    const std::vector<Instruction> prog = {
        Instruction::make_shfl(Opcode::SHFL_DOWN_F32, 0, 0, 1), // in-place shift down
        Instruction::make_shfl(Opcode::SHFL_XOR_F32, 1, 0, 1),  // swap neighbor pairs
        Instruction::make_exit()
    };
    w.execute_step(prog, {}, gmem, smem);
    EXPECT_FLOAT_EQ(w.read_f32(0, 0), 1.0f);
    EXPECT_FLOAT_EQ(w.read_f32(30, 0), 31.0f);
    EXPECT_FLOAT_EQ(w.read_f32(31, 0), 31.0f); // clamped self

    w.execute_step(prog, {}, gmem, smem);
    EXPECT_FLOAT_EQ(w.read_f32(0, 1), 2.0f); // came from lane 1's R0 (=2.0f)
    EXPECT_FLOAT_EQ(w.read_f32(1, 1), 1.0f); // came from lane 0's R0 (=1.0f)
}

TEST(Stage2Tests, AtomicContentionSerialization) {
    const GPUConfig cfg = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    SetAssociativeCache l1(cfg.l1_cache.size_kb, cfg.l1_cache.line_size_bytes,
                           cfg.l1_cache.associativity, cfg.l1_cache.write_policy);
    MemorySubsystem mem(cfg);

    // 32 lanes hammering the exact same 4B address -> 31 extra contention cycles.
    const std::vector<uint64_t> same_addr(32, 0x0000);
    const auto res = mem.try_access_atomic_warp(l1, 0, same_addr, 0);
    ASSERT_TRUE(res.accepted);
    EXPECT_EQ(mem.stats().atomic_ops, 32u);
    EXPECT_EQ(mem.stats().atomic_contention_cycles, 31u);
    EXPECT_FALSE(l1.contains(0x0000)); // L1 bypass verified
}

TEST(Stage2Tests, ReductionShflMatchesSharedAndCutsBarriers) {
    const GPUConfig cfg = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    const GPUArchitecture arch(cfg);

    constexpr uint32_t N = 4096;
    constexpr uint32_t block = 128;
    constexpr uint32_t grid = N / block;
    MemorySpace mem_s(4 * 1024 * 1024);
    const uint64_t d_in = mem_s.allocate(N * sizeof(float));
    const uint64_t d_out = mem_s.allocate(grid * sizeof(float));
    std::vector<float> in(N);
    float expected_total = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
        in[i] = static_cast<float>((i % 13) + 1) * 0.25f;
        expected_total += in[i];
    }
    mem_s.copy_to_device(d_in, in.data(), N * sizeof(float));
    MemorySpace mem_shfl = mem_s;

    KernelLaunch k_smem{"reduction_f32", Dim3{grid, 1, 1}, Dim3{block, 1, 1}, 32,
                        block * sizeof(float), workloads::build_reduction_f32_program(),
                        {d_in, d_out, N}};
    KernelLaunch k_shfl{"reduction_shfl_f32", Dim3{grid, 1, 1}, Dim3{block, 1, 1}, 32,
                        (block / 32u) * sizeof(float), workloads::build_reduction_shfl_f32_program(),
                        {d_in, d_out, N}};

    CycleSimulator sim(arch);
    const CycleStats s_smem = sim.run(k_smem, mem_s);
    const CycleStats s_shfl = sim.run(k_shfl, mem_shfl);

    std::vector<float> out_smem(grid), out_shfl(grid);
    mem_s.copy_from_device(out_smem.data(), d_out, grid * sizeof(float));
    mem_shfl.copy_from_device(out_shfl.data(), d_out, grid * sizeof(float));
    float sum_smem = 0.0f, sum_shfl = 0.0f;
    for (uint32_t i = 0; i < grid; ++i) {
        sum_smem += out_smem[i];
        sum_shfl += out_shfl[i];
    }
    EXPECT_NEAR(sum_smem, expected_total, 1e-2f);
    EXPECT_NEAR(sum_shfl, expected_total, 1e-2f);
    EXPECT_LT(s_shfl.stall_barrier, s_smem.stall_barrier);
    EXPECT_LT(s_shfl.total_cycles, s_smem.total_cycles);
}

TEST(Stage2Tests, BfsPageRankSsspCsrCorrectness) {
    const GPUConfig cfg = GPUConfig::load_from_file(repo_root() / "config/gpu_config_v2.json");
    const GPUArchitecture arch(cfg);

    // Directed weighted graph (V=8, unreachable vertex 7, hub vertex 4, cycle 2->1->3):
    //   0 -> 1 (w=2), 0 -> 2 (w=5)
    //   1 -> 2 (w=1), 1 -> 3 (w=4), 1 -> 4 (w=10)
    //   2 -> 4 (w=2), 2 -> 1 (w=1)
    //   3 -> 4 (w=1), 3 -> 5 (w=3)
    //   4 -> 5 (w=1), 4 -> 6 (w=7)
    //   5 -> 6 (w=2)
    //   6 -> (none)
    //   7 -> (unreachable)
    const uint32_t V = 8;
    const std::vector<uint32_t> row_ptr = {0, 2, 5, 7, 9, 11, 12, 12, 12};
    const std::vector<uint32_t> col_idx = {1, 2, 2, 3, 4, 4, 1, 4, 5, 5, 6, 6};
    const std::vector<uint32_t> weights = {2, 5, 1, 4, 10, 2, 1, 1, 3, 1, 7, 2};
    const uint32_t INF = workloads::kGraphInf;

    // 1. BFS (multi-level push using ATOM_CAS_U32 + ATOM_ADD_U32)
    {
        MemorySpace mem(1024 * 1024);
        const uint64_t d_rp = mem.allocate(row_ptr.size() * 4);
        const uint64_t d_ci = mem.allocate(col_idx.size() * 4);
        const uint64_t d_dist = mem.allocate(V * 4);
        const uint64_t d_chg = mem.allocate(4);
        mem.copy_to_device(d_rp, row_ptr.data(), row_ptr.size() * 4);
        mem.copy_to_device(d_ci, col_idx.data(), col_idx.size() * 4);
        std::vector<uint32_t> dist(V, INF);
        dist[0] = 0;
        mem.copy_to_device(d_dist, dist.data(), V * 4);

        CycleSimulator sim(arch);
        uint64_t total_atomics = 0;
        for (uint32_t lvl = 0; lvl < V; ++lvl) {
            const uint32_t zero = 0;
            mem.copy_to_device(d_chg, &zero, 4);
            KernelLaunch k{"bfs", Dim3{1, 1, 1}, Dim3{32, 1, 1}, 28, 0,
                           workloads::build_bfs_level_csr_program(),
                           {d_rp, d_ci, d_dist, d_chg, V, lvl}};
            const CycleStats st = sim.run(k, mem);
            total_atomics += st.atomic_ops;
            uint32_t changed = 0;
            mem.copy_from_device(&changed, d_chg, 4);
            if (changed == 0) {
                break;
            }
        }
        mem.copy_from_device(dist.data(), d_dist, V * 4);
        const std::vector<uint32_t> expected_bfs = {0, 1, 1, 2, 2, 3, 3, INF};
        EXPECT_EQ(dist, expected_bfs);
        EXPECT_GT(total_atomics, 0u);
    }

    // 2. PageRank push (1 iteration using ATOM_ADD_F32)
    {
        MemorySpace mem(1024 * 1024);
        const uint64_t d_rp = mem.allocate(row_ptr.size() * 4);
        const uint64_t d_ci = mem.allocate(col_idx.size() * 4);
        const uint64_t d_out = mem.allocate(V * 4);
        const uint64_t d_next = mem.allocate(V * 4);
        mem.copy_to_device(d_rp, row_ptr.data(), row_ptr.size() * 4);
        mem.copy_to_device(d_ci, col_idx.data(), col_idx.size() * 4);
        std::vector<float> contrib(V, 0.0f), ref_next(V, 0.0f), got_next(V, 0.0f);
        for (uint32_t u = 0; u < V; ++u) {
            const uint32_t deg = row_ptr[u + 1] - row_ptr[u];
            contrib[u] = (deg > 0) ? (1.0f / static_cast<float>(deg)) : 0.0f;
            for (uint32_t e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
                ref_next[col_idx[e]] += contrib[u];
            }
        }
        mem.copy_to_device(d_out, contrib.data(), V * 4);
        mem.copy_to_device(d_next, got_next.data(), V * 4);

        CycleSimulator sim(arch);
        KernelLaunch k{"pagerank", Dim3{1, 1, 1}, Dim3{32, 1, 1}, 24, 0,
                       workloads::build_pagerank_push_csr_program(),
                       {d_rp, d_ci, d_out, d_next, V}};
        const CycleStats st = sim.run(k, mem);
        mem.copy_from_device(got_next.data(), d_next, V * 4);
        for (uint32_t v = 0; v < V; ++v) {
            EXPECT_NEAR(got_next[v], ref_next[v], 1e-5f) << "vertex " << v;
        }
        EXPECT_EQ(st.atomic_ops, col_idx.size());
    }

    // 3. Weighted SSSP (Bellman-Ford relaxation using ATOM_MIN_U32)
    {
        MemorySpace mem(1024 * 1024);
        const uint64_t d_rp = mem.allocate(row_ptr.size() * 4);
        const uint64_t d_ci = mem.allocate(col_idx.size() * 4);
        const uint64_t d_w = mem.allocate(weights.size() * 4);
        const uint64_t d_dist = mem.allocate(V * 4);
        const uint64_t d_chg = mem.allocate(4);
        mem.copy_to_device(d_rp, row_ptr.data(), row_ptr.size() * 4);
        mem.copy_to_device(d_ci, col_idx.data(), col_idx.size() * 4);
        mem.copy_to_device(d_w, weights.data(), weights.size() * 4);
        std::vector<uint32_t> dist(V, INF);
        dist[0] = 0;
        mem.copy_to_device(d_dist, dist.data(), V * 4);

        CycleSimulator sim(arch);
        for (uint32_t iter = 0; iter < V; ++iter) {
            const uint32_t zero = 0;
            mem.copy_to_device(d_chg, &zero, 4);
            KernelLaunch k{"sssp", Dim3{1, 1, 1}, Dim3{32, 1, 1}, 32, 0,
                           workloads::build_sssp_relax_csr_program(),
                           {d_rp, d_ci, d_w, d_dist, d_chg, V}};
            (void)sim.run(k, mem);
            uint32_t changed = 0;
            mem.copy_from_device(&changed, d_chg, 4);
            if (changed == 0) {
                break;
            }
        }
        mem.copy_from_device(dist.data(), d_dist, V * 4);
        // 0->1 (2), 0->1->2 (3), 0->1->3 (6), 0->1->2->4 (5), 0->1->2->4->5 (6), 0->1->2->4->5->6 (8)
        const std::vector<uint32_t> expected_sssp = {0, 2, 3, 6, 5, 6, 8, INF};
        EXPECT_EQ(dist, expected_sssp);
    }
}
