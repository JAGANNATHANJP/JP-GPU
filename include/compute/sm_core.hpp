#pragma once
/// @file sm_core.hpp
/// @brief Cycle-level Streaming Multiprocessor (SM) execution unit.

#include "architecture/gpu_config.hpp"
#include "compute/execution_pipeline.hpp"
#include "compute/thread_block.hpp"
#include "memory/cache.hpp"
#include "memory/memory_space.hpp"
#include "memory/memory_subsystem.hpp"
#include "scheduler/scoreboard.hpp"
#include "scheduler/warp_scheduler.hpp"

#include <cstdint>
#include <deque>
#include <list>
#include <optional>
#include <vector>

namespace jpgpu {

/// Per-SM cycle-level counters.
struct SMStats {
    uint64_t blocks_executed         = 0;
    uint64_t warps_executed          = 0;
    uint64_t warp_instructions_issued = 0;
    uint64_t fp32_ops                = 0;
    uint64_t fp64_ops                = 0;
    uint64_t int32_ops               = 0;
    uint64_t stall_data_dependency   = 0;  // == stall_long_scoreboard + stall_short_scoreboard
    uint64_t stall_long_scoreboard   = 0;  // waiting on L2/DRAM/cp.async.wait
    uint64_t stall_short_scoreboard  = 0;  // waiting on ALU/SMEM/L1
    uint64_t stall_mshr_full         = 0;  // L1 MSHR table saturated
    uint64_t stall_pipe_structural   = 0;
    uint64_t stall_barrier           = 0;
    uint64_t stall_not_selected      = 0;  // eligible warp-cycles deferred behind another picked warp
    uint64_t reg_bank_conflicts      = 0;
    uint64_t reg_bank_conflict_cycles = 0;
    uint64_t active_warp_cycles      = 0;
    uint64_t active_cycles           = 0;
    uint64_t max_inflight_cycle      = 0;
};

/// Models one SM with sub-core partitioned warp schedulers, a per-warp scoreboard,
/// type-segregated execution pipeline pools, and hardware occupancy limits.
class SMCore {
public:
    SMCore(uint32_t sm_id,
           const GPUConfig& config,
           std::optional<PipelineLatencies> latencies_override = std::nullopt);

    [[nodiscard]] uint32_t sm_id() const noexcept { return sm_id_; }
    [[nodiscard]] bool idle() const noexcept { return blocks_.empty(); }
    [[nodiscard]] uint32_t resident_blocks() const noexcept {
        return static_cast<uint32_t>(blocks_.size());
    }
    [[nodiscard]] uint32_t resident_warps() const noexcept { return used_warps_; }

    /// Check all 4 SM occupancy limits (block slots, warps, registers, shared memory).
    [[nodiscard]] bool can_accept_block(uint32_t warps_needed,
                                        uint32_t regs_needed,
                                        uint32_t shared_mem_bytes) const noexcept;

    /// Assign a thread block onto this SM, reserving hardware resources and warp slots.
    void assign_block(ThreadBlock block, uint32_t regs_per_thread, uint32_t shared_mem_bytes);

    /// Advance this SM by one clock cycle.
    /// If `mem_subsystem` is non-null, global/shared ops use detailed coalescing,
    /// bank-conflict, L1/L2 cache, crossbar, and DDR queuing latencies.
    void step_cycle(uint64_t cycle,
                    const std::vector<Instruction>& program,
                    const std::vector<uint64_t>& kernel_params,
                    MemorySpace& global_mem,
                    MemorySubsystem* mem_subsystem = nullptr);

    [[nodiscard]] const SMStats& stats() const noexcept { return stats_; }
    [[nodiscard]] const SMExecutionPipelines& pipelines() const noexcept { return pipelines_; }
    [[nodiscard]] const SetAssociativeCache& l1_cache() const noexcept { return l1_cache_; }

private:
    struct ResidentBlock {
        ThreadBlock block;
        uint32_t regs_used        = 0;
        uint32_t shared_used      = 0;
        std::vector<uint32_t> slot_ids;
    };

    struct WarpSlotRef {
        bool occupied = false;
        std::list<ResidentBlock>::iterator block_it;
        size_t warp_index_in_block = 0;
        uint64_t long_latency_until = 0;
        uint64_t open_cp_async_ready = 0;
        std::deque<uint64_t> committed_cp_async_groups;
    };

    void retire_finished_blocks();

    uint32_t sm_id_ = 0;
    const GPUConfig& config_;
    Scoreboard scoreboard_;
    std::vector<WarpScheduler> schedulers_;
    SMExecutionPipelines pipelines_;
    SetAssociativeCache l1_cache_;

    std::list<ResidentBlock> blocks_;
    std::vector<WarpSlotRef> slots_;

    uint32_t used_warps_        = 0;
    uint32_t used_registers_    = 0;
    uint32_t used_shared_bytes_ = 0;
    SMStats stats_;
};

} // namespace jpgpu
