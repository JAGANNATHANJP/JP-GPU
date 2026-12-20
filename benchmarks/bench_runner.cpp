/// @file bench_runner.cpp
/// @brief Controlled JP-HPC v1.0 benchmark suite exporting simulated metrics to CSV.

#include "architecture/gpu_architecture.hpp"
#include "memory/memory_space.hpp"
#include "simulator/cycle_simulator.hpp"
#include "workloads/matrix_multiply/matrix_multiply.hpp"
#include "workloads/reduction/reduction.hpp"
#include "workloads/graph_analytics/graph_workloads.hpp"
#include "workloads/stencil/stencil.hpp"
#include "workloads/vector_add/vector_add.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace jpgpu;
namespace fs = std::filesystem;

namespace {

struct BenchRow {
    std::string workload;
    std::string precision;
    std::string policy;
    CycleStats  stats;
    double      host_ms = 0.0;
};

BenchRow run_bench(const std::string& workload,
                   const std::string& precision,
                   const GPUConfig& base_cfg,
                   const std::string& policy,
                   const KernelLaunch& launch,
                   MemorySpace& mem) {
    GPUConfig cfg = base_cfg;
    cfg.scheduler.policy = policy;
    GPUArchitecture gpu(cfg);
    CycleSimulator sim(gpu);

    const auto t0 = std::chrono::steady_clock::now();
    CycleStats stats = sim.run(launch, mem);
    const auto t1 = std::chrono::steady_clock::now();
    const double host_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return BenchRow{workload, precision, policy, std::move(stats), host_ms};
}

} // namespace

int main(int argc, char* argv[]) {
    fs::path config_path = "config/gpu_config.json";
    fs::path out_csv = "results/benchmark_results.csv";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            out_csv = argv[++i];
        }
    }

    try {
        GPUConfig base_cfg = GPUConfig::load_from_file(config_path);
        fs::create_directories(out_csv.parent_path());

        std::vector<BenchRow> rows;

        // 1. Vector Add FP32 (N=4096) across all 3 scheduling policies
        {
            constexpr uint32_t N = 4096;
            MemorySpace mem(4 * 1024 * 1024);
            const uint64_t d_a = mem.allocate(N * sizeof(float));
            const uint64_t d_b = mem.allocate(N * sizeof(float));
            const uint64_t d_c = mem.allocate(N * sizeof(float));
            std::vector<float> a(N, 1.0f), b(N, 2.0f);
            mem.copy_to_device(d_a, a.data(), N * sizeof(float));
            mem.copy_to_device(d_b, b.data(), N * sizeof(float));

            KernelLaunch launch{"vector_add_f32", Dim3{32, 1, 1}, Dim3{128, 1, 1}, 32, 0,
                                workloads::build_vector_add_f32_program(), {d_a, d_b, d_c, N}};
            for (const char* pol : {"round_robin", "greedy", "two_level"}) {
                rows.push_back(run_bench("vector_add_f32", "FP32", base_cfg, pol, launch, mem));
            }
        }

        // 2. Vector Add FP64 (N=2048)
        {
            constexpr uint32_t N = 2048;
            MemorySpace mem(4 * 1024 * 1024);
            const uint64_t d_a = mem.allocate(N * sizeof(double));
            const uint64_t d_b = mem.allocate(N * sizeof(double));
            const uint64_t d_c = mem.allocate(N * sizeof(double));
            std::vector<double> a(N, 1.0), b(N, 2.0);
            mem.copy_to_device(d_a, a.data(), N * sizeof(double));
            mem.copy_to_device(d_b, b.data(), N * sizeof(double));

            KernelLaunch launch{"vector_add_f64", Dim3{16, 1, 1}, Dim3{128, 1, 1}, 32, 0,
                                workloads::build_vector_add_f64_program(), {d_a, d_b, d_c, N}};
            rows.push_back(run_bench("vector_add_f64", "FP64", base_cfg, "greedy", launch, mem));
        }

        // 3. Parallel Reduction FP32 (N=4096, block=128)
        {
            constexpr uint32_t N = 4096;
            constexpr uint32_t block = 128;
            constexpr uint32_t grid = N / block;
            MemorySpace mem(4 * 1024 * 1024);
            const uint64_t d_in = mem.allocate(N * sizeof(float));
            const uint64_t d_out = mem.allocate(grid * sizeof(float));
            std::vector<float> in(N, 1.0f);
            mem.copy_to_device(d_in, in.data(), N * sizeof(float));

            KernelLaunch launch{"reduction_f32", Dim3{grid, 1, 1}, Dim3{block, 1, 1}, 32,
                                block * sizeof(float), workloads::build_reduction_f32_program(),
                                {d_in, d_out, N}};
            rows.push_back(run_bench("reduction_f32", "FP32", base_cfg, "greedy", launch, mem));

            KernelLaunch shfl_launch{"reduction_shfl_f32", Dim3{grid, 1, 1}, Dim3{block, 1, 1}, 32,
                                     (block / 32u) * sizeof(float),
                                     workloads::build_reduction_shfl_f32_program(),
                                     {d_in, d_out, N}};
            rows.push_back(run_bench("reduction_shfl_f32", "FP32", base_cfg, "greedy", shfl_launch, mem));
        }

        // 4. GEMM Naive vs Tiled Padded FP32 (N=32, TILE=16)
        {
            constexpr uint32_t N = 32;
            constexpr uint32_t TILE = 16;
            constexpr uint32_t grid = N / TILE;
            MemorySpace mem(4 * 1024 * 1024);
            const uint64_t d_a = mem.allocate(N * N * sizeof(float));
            const uint64_t d_b = mem.allocate(N * N * sizeof(float));
            const uint64_t d_c = mem.allocate(N * N * sizeof(float));
            std::vector<float> init(N * N, 0.5f);
            mem.copy_to_device(d_a, init.data(), init.size() * sizeof(float));
            mem.copy_to_device(d_b, init.data(), init.size() * sizeof(float));

            KernelLaunch naive{"gemm_naive_f32", Dim3{grid, grid, 1}, Dim3{TILE, TILE, 1}, 32, 0,
                               workloads::build_gemm_naive_f32_program(), {d_a, d_b, d_c, N}};
            rows.push_back(run_bench("gemm_naive_f32", "FP32", base_cfg, "greedy", naive, mem));

            KernelLaunch tiled_unpad{"gemm_tiled_unpad_f32", Dim3{grid, grid, 1}, Dim3{TILE, TILE, 1}, 40,
                                     2u * TILE * TILE * sizeof(float),
                                     workloads::build_gemm_tiled_f32_program(TILE, false),
                                     {d_a, d_b, d_c, N}};
            rows.push_back(run_bench("gemm_tiled_unpad_f32", "FP32", base_cfg, "greedy", tiled_unpad, mem));

            KernelLaunch tiled_pad{"gemm_tiled_pad_f32", Dim3{grid, grid, 1}, Dim3{TILE, TILE, 1}, 40,
                                   2u * TILE * (TILE + 1u) * sizeof(float),
                                   workloads::build_gemm_tiled_f32_program(TILE, true),
                                   {d_a, d_b, d_c, N}};
            rows.push_back(run_bench("gemm_tiled_pad_f32", "FP32", base_cfg, "greedy", tiled_pad, mem));

            KernelLaunch async_tiled{"gemm_async_32_f32", Dim3{grid, grid, 1}, Dim3{TILE, TILE, 1}, 40,
                                     4u * TILE * TILE * sizeof(float),
                                     workloads::build_gemm_async_tiled_f32_program(TILE, false, CacheHint::CG),
                                     {d_a, d_b, d_c, N}};
            rows.push_back(run_bench("gemm_async_32_f32", "FP32", base_cfg, "greedy", async_tiled, mem));
        }

        // 4b. Larger GEMM FP32 (N=64, TILE=16 -> 16 blocks, 48 KB A/B/C) for tiling & cp.async delta
        {
            constexpr uint32_t N = 64;
            constexpr uint32_t TILE = 16;
            constexpr uint32_t grid = N / TILE;
            MemorySpace mem(8 * 1024 * 1024);
            const uint64_t d_a = mem.allocate(N * N * sizeof(float));
            const uint64_t d_b = mem.allocate(N * N * sizeof(float));
            const uint64_t d_c = mem.allocate(N * N * sizeof(float));
            std::vector<float> init(N * N, 0.5f);
            mem.copy_to_device(d_a, init.data(), init.size() * sizeof(float));
            mem.copy_to_device(d_b, init.data(), init.size() * sizeof(float));

            KernelLaunch naive64{"gemm_naive_64_f32", Dim3{grid, grid, 1}, Dim3{TILE, TILE, 1}, 32, 0,
                                 workloads::build_gemm_naive_f32_program(), {d_a, d_b, d_c, N}};
            rows.push_back(run_bench("gemm_naive_64_f32", "FP32", base_cfg, "greedy", naive64, mem));

            KernelLaunch tiled64{"gemm_tiled_64_f32", Dim3{grid, grid, 1}, Dim3{TILE, TILE, 1}, 40,
                                 2u * TILE * TILE * sizeof(float),
                                 workloads::build_gemm_tiled_f32_program(TILE, false),
                                 {d_a, d_b, d_c, N}};
            rows.push_back(run_bench("gemm_tiled_64_f32", "FP32", base_cfg, "greedy", tiled64, mem));

            KernelLaunch async64{"gemm_async_64_f32", Dim3{grid, grid, 1}, Dim3{TILE, TILE, 1}, 40,
                                 4u * TILE * TILE * sizeof(float),
                                 workloads::build_gemm_async_tiled_f32_program(TILE, false, CacheHint::CG),
                                 {d_a, d_b, d_c, N}};
            rows.push_back(run_bench("gemm_async_64_f32", "FP32", base_cfg, "greedy", async64, mem));
        }

        // 5. 1D Stencil FP32 (N=4096) & FP64 (N=2048)
        {
            constexpr uint32_t N32 = 4096;
            MemorySpace mem32(4 * 1024 * 1024);
            const uint64_t d_in = mem32.allocate(N32 * sizeof(float));
            const uint64_t d_out = mem32.allocate(N32 * sizeof(float));
            std::vector<float> in(N32, 1.0f);
            mem32.copy_to_device(d_in, in.data(), N32 * sizeof(float));
            KernelLaunch launch{"stencil1d_f32", Dim3{32, 1, 1}, Dim3{128, 1, 1}, 32, 0,
                                workloads::build_stencil1d_f32_program(), {d_in, d_out, N32}};
            rows.push_back(run_bench("stencil1d_f32", "FP32", base_cfg, "greedy", launch, mem32));
        }
        {
            constexpr uint32_t N64 = 2048;
            MemorySpace mem64(4 * 1024 * 1024);
            const uint64_t d_in = mem64.allocate(N64 * sizeof(double));
            const uint64_t d_out = mem64.allocate(N64 * sizeof(double));
            std::vector<double> in(N64, 1.0);
            mem64.copy_to_device(d_in, in.data(), N64 * sizeof(double));
            KernelLaunch launch{"stencil1d_f64", Dim3{16, 1, 1}, Dim3{128, 1, 1}, 32, 0,
                                workloads::build_stencil1d_f64_program(), {d_in, d_out, N64}};
            rows.push_back(run_bench("stencil1d_f64", "FP64", base_cfg, "greedy", launch, mem64));
        }

        // 6. Synthetic CSR Graph Analytics (V=256, avg degree 8 + hub contention)
        {
            constexpr uint32_t V = 256;
            std::vector<uint32_t> row_ptr(V + 1, 0);
            std::vector<uint32_t> col_idx;
            std::vector<uint32_t> weights;
            for (uint32_t u = 0; u < V; ++u) {
                row_ptr[u] = static_cast<uint32_t>(col_idx.size());
                // 4 local edges + 2 strided irregular edges + 2 hub edges (to vertices 0..3)
                for (uint32_t k = 1; k <= 4; ++k) {
                    col_idx.push_back((u + k) % V);
                    weights.push_back(k);
                }
                col_idx.push_back((u * 37u + 13u) % V);
                weights.push_back(3);
                col_idx.push_back((u * 73u + 29u) % V);
                weights.push_back(5);
                col_idx.push_back(u % 4u);
                weights.push_back(2);
                col_idx.push_back((u + 1u) % 4u);
                weights.push_back(4);
            }
            row_ptr[V] = static_cast<uint32_t>(col_idx.size());

            MemorySpace mem(4 * 1024 * 1024);
            const uint64_t d_rp = mem.allocate(row_ptr.size() * 4);
            const uint64_t d_ci = mem.allocate(col_idx.size() * 4);
            const uint64_t d_w = mem.allocate(weights.size() * 4);
            const uint64_t d_out = mem.allocate(V * 4);
            const uint64_t d_next = mem.allocate(V * 4);
            const uint64_t d_dist = mem.allocate(V * 4);
            const uint64_t d_chg = mem.allocate(4);
            mem.copy_to_device(d_rp, row_ptr.data(), row_ptr.size() * 4);
            mem.copy_to_device(d_ci, col_idx.data(), col_idx.size() * 4);
            mem.copy_to_device(d_w, weights.data(), weights.size() * 4);

            std::vector<float> contrib(V, 0.125f), zeros_f(V, 0.0f);
            mem.copy_to_device(d_out, contrib.data(), V * 4);
            mem.copy_to_device(d_next, zeros_f.data(), V * 4);
            KernelLaunch pr{"pagerank_csr", Dim3{V / 64u, 1, 1}, Dim3{64, 1, 1}, 24, 0,
                            workloads::build_pagerank_push_csr_program(),
                            {d_rp, d_ci, d_out, d_next, V}};
            rows.push_back(run_bench("pagerank_csr", "FP32", base_cfg, "greedy", pr, mem));

            std::vector<uint32_t> dist_bfs(V, workloads::kGraphInf);
            for (uint32_t i = 0; i < 32; ++i) dist_bfs[i] = 0; // seed frontier for active work
            mem.copy_to_device(d_dist, dist_bfs.data(), V * 4);
            const uint32_t zero = 0;
            mem.copy_to_device(d_chg, &zero, 4);
            KernelLaunch bfs{"bfs_csr", Dim3{V / 64u, 1, 1}, Dim3{64, 1, 1}, 28, 0,
                             workloads::build_bfs_level_csr_program(),
                             {d_rp, d_ci, d_dist, d_chg, V, 0u}};
            rows.push_back(run_bench("bfs_csr", "INT32", base_cfg, "greedy", bfs, mem));

            std::vector<uint32_t> dist_sssp(V, 100);
            mem.copy_to_device(d_dist, dist_sssp.data(), V * 4);
            mem.copy_to_device(d_chg, &zero, 4);
            KernelLaunch sssp{"sssp_csr", Dim3{V / 64u, 1, 1}, Dim3{64, 1, 1}, 32, 0,
                              workloads::build_sssp_relax_csr_program(),
                              {d_rp, d_ci, d_w, d_dist, d_chg, V}};
            rows.push_back(run_bench("sssp_csr", "INT32", base_cfg, "greedy", sssp, mem));
        }

        // Write CSV + print stdout table
        std::ofstream ofs(out_csv);
        ofs << "workload,precision,policy,total_cycles,sim_time_us,ipc,total_flops,gflops,"
               "dram_bytes,dram_bw_gbps,arithmetic_intensity,l1_hit_rate_pct,l2_hit_rate_pct,"
               "coalescing_eff_pct,stall_dep,stall_struct,stall_barrier,"
               "shared_bank_conflicts,shared_conflict_cycles,host_runtime_ms,"
               "stall_long_sb,stall_short_sb,stall_mshr_full,stall_not_selected,"
               "l1_mshr_merges,l2_wb_hits,l2_wb_misses,dram_row_hit_pct,dram_rw_turnarounds,"
               "reg_bank_conflicts,reg_bank_conflict_cycles,atomic_ops,atomic_contention_cycles\n";

        std::cout << std::left << std::setw(22) << "Workload"
                  << std::setw(13) << "Policy"
                  << std::right << std::setw(8) << "Cycles"
                  << std::setw(8) << "IPC"
                  << std::setw(10) << "GFLOP/s"
                  << std::setw(10) << "DRAM(B)"
                  << std::setw(8) << "AI"
                  << std::setw(8) << "L1%"
                  << std::setw(8) << "Coal%"
                  << std::setw(9) << "DepStl"
                  << std::setw(8) << "BCyc"
                  << std::setw(8) << "LongSB"
                  << std::setw(8) << "MSHR"
                  << std::setw(8) << "RowHit%"
                  << std::setw(7) << "RegBC"
                  << std::setw(8) << "AtomOps"
                  << std::setw(10) << "Host(ms)" << "\n";
        std::cout << std::string(112, '-') << "\n";

        for (const auto& r : rows) {
            const uint64_t flops = (r.precision == "FP64") ? r.stats.fp64_ops : r.stats.fp32_ops;
            const double gflops = (r.precision == "FP64") ? r.stats.simulated_fp64_gflops
                                                          : r.stats.simulated_fp32_gflops;
            const double ai = (r.stats.dram_bytes_transferred > 0)
                                  ? static_cast<double>(flops) /
                                        static_cast<double>(r.stats.dram_bytes_transferred)
                                  : 0.0;

            ofs << r.workload << "," << r.precision << "," << r.policy << ","
                << r.stats.total_cycles << "," << std::fixed << std::setprecision(4)
                << r.stats.simulated_time_us << "," << r.stats.ipc << ","
                << flops << "," << gflops << ","
                << r.stats.dram_bytes_transferred << "," << r.stats.effective_dram_bw_gbps << ","
                << ai << "," << r.stats.l1_hit_rate_pct << "," << r.stats.l2_hit_rate_pct << ","
                << r.stats.coalescing_efficiency_pct << ","
                << r.stats.stall_data_dependency << "," << r.stats.stall_pipe_structural << ","
                << r.stats.stall_barrier << ","
                << r.stats.shared_mem_bank_conflicts << "," << r.stats.shared_mem_conflict_cycles << ","
                << r.host_ms << ","
                << r.stats.stall_long_scoreboard << "," << r.stats.stall_short_scoreboard << ","
                << r.stats.stall_mshr_full << "," << r.stats.stall_not_selected << ","
                << r.stats.l1_mshr_merges << "," << r.stats.l2_wb_hits << ","
                << r.stats.l2_wb_misses << "," << r.stats.dram_row_hit_rate_pct << ","
                << r.stats.dram_rw_turnarounds << ","
                << r.stats.reg_bank_conflicts << "," << r.stats.reg_bank_conflict_cycles << ","
                << r.stats.atomic_ops << "," << r.stats.atomic_contention_cycles << "\n";

            std::cout << std::left << std::setw(22) << r.workload
                      << std::setw(13) << r.policy
                      << std::right << std::setw(8) << r.stats.total_cycles
                      << std::setw(8) << std::fixed << std::setprecision(2) << r.stats.ipc
                      << std::setw(10) << std::setprecision(2) << gflops
                      << std::setw(10) << r.stats.dram_bytes_transferred
                      << std::setw(8) << std::setprecision(2) << ai
                      << std::setw(8) << std::setprecision(1) << r.stats.l1_hit_rate_pct
                      << std::setw(8) << std::setprecision(1) << r.stats.coalescing_efficiency_pct
                      << std::setw(9) << r.stats.stall_data_dependency
                      << std::setw(8) << r.stats.shared_mem_conflict_cycles
                      << std::setw(8) << r.stats.stall_long_scoreboard
                      << std::setw(8) << r.stats.stall_mshr_full
                      << std::setw(8) << std::setprecision(1) << r.stats.dram_row_hit_rate_pct
                      << std::setw(7) << r.stats.reg_bank_conflict_cycles
                      << std::setw(8) << r.stats.atomic_ops
                      << std::setw(10) << std::setprecision(1) << r.host_ms << "\n";
        }

        std::cout << "\nSaved simulated benchmark CSV (not physical GPU measurements) to: "
                  << out_csv << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FATAL: " << e.what() << "\n";
        return 1;
    }
}
