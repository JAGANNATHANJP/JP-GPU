/// @file cycle_simulator.cpp
/// @brief Implementation of Level 2 cycle-level GPU performance simulator.

#include "simulator/cycle_simulator.hpp"
#include "compute/sm_core.hpp"
#include "compute/thread_block.hpp"
#include "memory/memory_subsystem.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace jpgpu {

CycleSimulator::CycleSimulator(const GPUArchitecture& arch,
                               std::optional<PipelineLatencies> latencies_override)
    : config_(arch.config())
    , latencies_override_(latencies_override)
{
}

CycleStats CycleSimulator::run(const KernelLaunch& kernel,
                               MemorySpace& global_mem,
                               std::optional<uint64_t> max_cycles_override) const {
    validate_kernel_launch(config_, kernel);

    const uint64_t max_cycles = max_cycles_override.value_or(config_.simulation.max_cycles);
    const uint32_t num_sms = config_.compute.num_compute_units;
    const uint32_t threads_per_block = kernel.block_dim.x * kernel.block_dim.y * kernel.block_dim.z;
    const uint32_t warps_per_block =
        (threads_per_block + config_.compute.warp_size - 1u) / config_.compute.warp_size;
    const uint32_t regs_per_block =
        warps_per_block * config_.compute.warp_size * kernel.regs_per_thread;
    const uint32_t shared_kb = std::max<uint32_t>(1u, (kernel.shared_mem_bytes + 1023u) / 1024u);

    std::vector<SMCore> sms;
    sms.reserve(num_sms);
    for (uint32_t sm_id = 0; sm_id < num_sms; ++sm_id) {
        sms.emplace_back(sm_id, config_, latencies_override_);
    }

    // Use the detailed memory hierarchy (coalescing, bank conflicts, L1/L2, crossbar, DDR)
    // unless caller explicitly passed flat PipelineLatencies overrides.
    std::optional<MemorySubsystem> mem_subsystem;
    if (!latencies_override_.has_value()) {
        mem_subsystem.emplace(config_);
    }
    MemorySubsystem* mem_ptr = mem_subsystem.has_value() ? &(*mem_subsystem) : nullptr;

    // Precompute linear block coordinates for round-robin SM work distribution.
    std::vector<Dim3> pending_coords;
    const uint32_t total_blocks = kernel.grid_dim.x * kernel.grid_dim.y * kernel.grid_dim.z;
    pending_coords.reserve(total_blocks);
    for (uint32_t bz = 0; bz < kernel.grid_dim.z; ++bz) {
        for (uint32_t by = 0; by < kernel.grid_dim.y; ++by) {
            for (uint32_t bx = 0; bx < kernel.grid_dim.x; ++bx) {
                pending_coords.push_back(Dim3{bx, by, bz});
            }
        }
    }

    uint32_t next_block = 0;
    uint32_t rr_sm = 0;
    uint64_t cycle = 0;

    while (next_block < total_blocks ||
           std::any_of(sms.begin(), sms.end(), [](const SMCore& sm) { return !sm.idle(); })) {
        if (cycle >= max_cycles) {
            throw std::runtime_error(
                "CycleSimulator exceeded max_cycles (" + std::to_string(max_cycles) + ")");
        }

        // 1. Global Work Distributor: assign pending blocks round-robin across ready SMs.
        uint32_t idle_check_passes = 0;
        while (next_block < total_blocks && idle_check_passes < num_sms) {
            const uint32_t sm_idx = rr_sm;
            rr_sm = (rr_sm + 1u) % num_sms;
            if (sms[sm_idx].can_accept_block(warps_per_block, regs_per_block, kernel.shared_mem_bytes)) {
                ThreadBlock block(next_block,
                                  pending_coords[next_block],
                                  kernel.block_dim,
                                  kernel.grid_dim,
                                  config_.compute.warp_size,
                                  kernel.regs_per_thread,
                                  shared_kb);
                sms[sm_idx].assign_block(std::move(block), kernel.regs_per_thread, kernel.shared_mem_bytes);
                ++next_block;
                idle_check_passes = 0;
            } else {
                ++idle_check_passes;
            }
        }

        // 2. Advance every active SM by one cycle.
        for (auto& sm : sms) {
            if (!sm.idle()) {
                sm.step_cycle(cycle, kernel.program, kernel.params, global_mem, mem_ptr);
            }
        }

        ++cycle;
    }

    uint64_t max_inflight = 0;
    CycleStats out;
    out.blocks_per_sm.resize(num_sms, 0);
    uint64_t sum_active_warp_cycles = 0;

    for (uint32_t i = 0; i < num_sms; ++i) {
        const SMStats& s = sms[i].stats();
        const SMExecutionPipelines& p = sms[i].pipelines();

        out.blocks_per_sm[i] = s.blocks_executed;
        out.total_blocks += s.blocks_executed;
        out.total_warps += s.warps_executed;
        out.total_warp_instructions += s.warp_instructions_issued;
        out.fp32_ops += s.fp32_ops;
        out.fp64_ops += s.fp64_ops;
        out.int32_ops += s.int32_ops;
        out.stall_data_dependency += s.stall_data_dependency;
        out.stall_long_scoreboard += s.stall_long_scoreboard;
        out.stall_short_scoreboard += s.stall_short_scoreboard;
        out.stall_mshr_full += s.stall_mshr_full;
        out.stall_pipe_structural += s.stall_pipe_structural;
        out.stall_barrier += s.stall_barrier;
        out.stall_not_selected += s.stall_not_selected;
        out.reg_bank_conflicts += s.reg_bank_conflicts;
        out.reg_bank_conflict_cycles += s.reg_bank_conflict_cycles;
        out.pipe_accepted_int32 += p.pool(ExecPipeline::INT32).accepted_count();
        out.pipe_accepted_fp32 += p.pool(ExecPipeline::FP32).accepted_count();
        out.pipe_accepted_fp64 += p.pool(ExecPipeline::FP64).accepted_count();
        out.pipe_accepted_mem += p.pool(ExecPipeline::MEM).accepted_count();
        out.pipe_accepted_control += p.pool(ExecPipeline::CONTROL).accepted_count();

        sum_active_warp_cycles += s.active_warp_cycles;
        max_inflight = std::max(max_inflight, s.max_inflight_cycle);
    }

    out.total_cycles = std::max(cycle, max_inflight);
    if (out.total_cycles > max_cycles) {
        throw std::runtime_error(
            "CycleSimulator completion drain exceeded max_cycles (" + std::to_string(max_cycles) + ")");
    }

    if (out.total_cycles > 0) {
        const double cycles_d = static_cast<double>(out.total_cycles);
        const double clk_mhz = static_cast<double>(config_.clock.core_clock_mhz);
        out.simulated_time_us = cycles_d / clk_mhz;
        out.ipc = static_cast<double>(out.total_warp_instructions) / cycles_d;
        out.simulated_fp32_gflops = static_cast<double>(out.fp32_ops) * clk_mhz / (cycles_d * 1000.0);
        out.simulated_fp64_gflops = static_cast<double>(out.fp64_ops) * clk_mhz / (cycles_d * 1000.0);
        out.avg_active_warps_per_sm =
            static_cast<double>(sum_active_warp_cycles) / (cycles_d * static_cast<double>(num_sms));
        out.achieved_occupancy_pct =
            (out.avg_active_warps_per_sm / static_cast<double>(config_.compute.max_warps_per_sm)) * 100.0;
    }

    if (mem_subsystem.has_value()) {
        const MemorySubsystemStats& ms = mem_subsystem->stats();
        out.global_mem_transactions = ms.global_transactions;
        out.global_mem_useful_bytes = ms.global_useful_bytes;
        out.global_mem_transferred_bytes = ms.global_transferred_bytes;
        if (ms.global_transferred_bytes > 0) {
            out.coalescing_efficiency_pct =
                (static_cast<double>(ms.global_useful_bytes) /
                 static_cast<double>(ms.global_transferred_bytes)) * 100.0;
        }
        out.l1_hits = ms.l1_hits;
        out.l1_misses = ms.l1_misses;
        if (ms.l1_hits + ms.l1_misses > 0) {
            out.l1_hit_rate_pct =
                (static_cast<double>(ms.l1_hits) /
                 static_cast<double>(ms.l1_hits + ms.l1_misses)) * 100.0;
        }
        out.l1_mshr_merges = ms.l1_mshr_merges;
        out.l1_mshr_full_stalls = ms.l1_mshr_full_stalls;
        out.l2_hits = ms.l2_hits;
        out.l2_misses = ms.l2_misses;
        out.l2_demand_hits = ms.l2_demand_hits;
        out.l2_demand_misses = ms.l2_demand_misses;
        out.l2_wb_hits = ms.l2_wb_hits;
        out.l2_wb_misses = ms.l2_wb_misses;
        out.l2_mshr_merges = ms.l2_mshr_merges;
        out.l2_mshr_full_stalls = ms.l2_mshr_full_stalls;
        if (ms.l2_hits + ms.l2_misses > 0) {
            out.l2_hit_rate_pct =
                (static_cast<double>(ms.l2_hits) /
                 static_cast<double>(ms.l2_hits + ms.l2_misses)) * 100.0;
        }
        out.dram_requests = ms.dram_requests;
        out.dram_bytes_transferred = ms.dram_bytes_transferred;
        out.dram_row_hits = ms.dram_row_hits;
        out.dram_row_misses = ms.dram_row_misses;
        out.dram_row_empty = ms.dram_row_empty;
        const uint64_t row_total = ms.dram_row_hits + ms.dram_row_misses + ms.dram_row_empty;
        if (row_total > 0) {
            out.dram_row_hit_rate_pct =
                (static_cast<double>(ms.dram_row_hits) / static_cast<double>(row_total)) * 100.0;
        }
        out.dram_rw_turnarounds = ms.dram_rw_turnarounds;
        if (out.simulated_time_us > 0.0) {
            out.effective_dram_bw_gbps =
                static_cast<double>(ms.dram_bytes_transferred) / (out.simulated_time_us * 1000.0);
        }
        out.shared_mem_accesses = ms.shared_accesses;
        out.shared_mem_bank_conflicts = ms.shared_bank_conflicts;
        out.shared_mem_conflict_cycles = ms.shared_conflict_cycles;
        out.atomic_ops = ms.atomic_ops;
        out.atomic_contention_cycles = ms.atomic_contention_cycles;
    }

    return out;
}

} // namespace jpgpu
