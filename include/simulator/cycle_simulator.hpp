#pragma once
/// @file cycle_simulator.hpp
/// @brief Level 2 cycle-level GPU performance simulator across SMs.

#include "architecture/gpu_architecture.hpp"
#include "compute/execution_pipeline.hpp"
#include "memory/memory_space.hpp"
#include "simulator/functional_simulator.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace jpgpu {

/// Simulated GPU performance metrics produced by Level 2 cycle simulation.
/// Clearly separated from host wall-clock runtime and physical hardware measurements.
struct CycleStats {
    uint64_t total_cycles             = 0;
    double   simulated_time_us        = 0.0;
    uint64_t total_blocks             = 0;
    uint64_t total_warps              = 0;
    uint64_t total_warp_instructions  = 0;
    double   ipc                      = 0.0;  // warp instructions / total_cycles

    uint64_t fp32_ops                 = 0;
    uint64_t fp64_ops                 = 0;
    uint64_t int32_ops                = 0;
    double   simulated_fp32_gflops    = 0.0;
    double   simulated_fp64_gflops    = 0.0;

    double   avg_active_warps_per_sm  = 0.0;
    double   achieved_occupancy_pct   = 0.0;

    uint64_t stall_data_dependency    = 0;
    uint64_t stall_long_scoreboard    = 0;
    uint64_t stall_short_scoreboard   = 0;
    uint64_t stall_mshr_full          = 0;
    uint64_t stall_pipe_structural    = 0;
    uint64_t stall_barrier            = 0;
    uint64_t stall_not_selected       = 0;
    uint64_t reg_bank_conflicts       = 0;
    uint64_t reg_bank_conflict_cycles = 0;

    uint64_t pipe_accepted_int32      = 0;
    uint64_t pipe_accepted_fp32       = 0;
    uint64_t pipe_accepted_fp64       = 0;
    uint64_t pipe_accepted_mem        = 0;
    uint64_t pipe_accepted_control    = 0;

    // Detailed memory timing metrics (populated when latencies_override is not set)
    uint64_t global_mem_transactions      = 0;
    uint64_t global_mem_useful_bytes      = 0;
    uint64_t global_mem_transferred_bytes = 0;
    double   coalescing_efficiency_pct    = 0.0;

    uint64_t l1_hits                      = 0;
    uint64_t l1_misses                    = 0;
    double   l1_hit_rate_pct              = 0.0;
    uint64_t l1_mshr_merges               = 0;
    uint64_t l1_mshr_full_stalls          = 0;

    uint64_t l2_hits                      = 0;
    uint64_t l2_misses                    = 0;
    double   l2_hit_rate_pct              = 0.0;
    uint64_t l2_demand_hits               = 0;
    uint64_t l2_demand_misses             = 0;
    uint64_t l2_wb_hits                   = 0;
    uint64_t l2_wb_misses                 = 0;
    uint64_t l2_mshr_merges               = 0;
    uint64_t l2_mshr_full_stalls          = 0;

    uint64_t dram_requests                = 0;
    uint64_t dram_bytes_transferred       = 0;
    double   effective_dram_bw_gbps       = 0.0;
    uint64_t dram_row_hits                = 0;
    uint64_t dram_row_misses              = 0;
    uint64_t dram_row_empty               = 0;
    double   dram_row_hit_rate_pct        = 0.0;
    uint64_t dram_rw_turnarounds          = 0;

    uint64_t shared_mem_accesses          = 0;
    uint64_t shared_mem_bank_conflicts    = 0;
    uint64_t shared_mem_conflict_cycles   = 0;
    uint64_t atomic_ops                   = 0;
    uint64_t atomic_contention_cycles     = 0;

    std::vector<uint64_t> blocks_per_sm;
};

/// Level 2 cycle-level GPU performance simulator modeling work distribution,
/// SM occupancy limits, sub-core warp schedulers, scoreboard hazards, and pipeline ports.
class CycleSimulator {
public:
    explicit CycleSimulator(const GPUArchitecture& arch,
                            std::optional<PipelineLatencies> latencies_override = std::nullopt);

    [[nodiscard]] CycleStats run(const KernelLaunch& kernel,
                                 MemorySpace& global_mem,
                                 std::optional<uint64_t> max_cycles_override = std::nullopt) const;

private:
    GPUConfig config_;
    std::optional<PipelineLatencies> latencies_override_;
};

} // namespace jpgpu
