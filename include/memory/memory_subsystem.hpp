#pragma once
/// @file memory_subsystem.hpp
/// @brief Shared L2 cache, crossbar serialization, and DDR memory-controller queuing model.

#include "architecture/gpu_config.hpp"
#include "memory/cache.hpp"

#include <cstdint>
#include <vector>

namespace jpgpu {

/// Aggregate counters reported by the shared memory subsystem (L2 + crossbar + DRAM).
struct MemorySubsystemStats {
    uint64_t global_transactions       = 0;
    uint64_t global_useful_bytes       = 0;
    uint64_t global_transferred_bytes  = 0;
    uint64_t l1_hits                   = 0;
    uint64_t l1_misses                 = 0;
    uint64_t l2_hits                   = 0;
    uint64_t l2_misses                 = 0;
    uint64_t dram_requests             = 0;
    uint64_t dram_bytes_transferred    = 0;
    uint64_t shared_accesses           = 0;
    uint64_t shared_bank_conflicts     = 0;
    uint64_t shared_conflict_cycles    = 0;
};

/// Shared on-chip crossbar, partitioned L2 cache, and DDR memory controllers.
class MemorySubsystem {
public:
    explicit MemorySubsystem(const GPUConfig& config);

    /// Resolve a warp's global-memory instruction against the calling SM's L1 cache,
    /// the shared crossbar, partitioned L2 cache, and DDR memory controllers.
    /// Returns the worst-case completion latency (in core cycles) from `issue_cycle`.
    [[nodiscard]] uint32_t access_global_warp(SetAssociativeCache& l1_cache,
                                              const std::vector<uint64_t>& active_addrs,
                                              uint32_t elem_bytes,
                                              bool is_write,
                                              uint64_t issue_cycle);

    /// Resolve a warp's shared-memory instruction with 32-bank conflict accounting.
    [[nodiscard]] uint32_t access_shared_warp(const std::vector<uint64_t>& active_addrs,
                                              uint32_t elem_bytes);

    [[nodiscard]] const PartitionedL2Cache& l2() const noexcept { return l2_; }
    [[nodiscard]] const MemorySubsystemStats& stats() const noexcept { return stats_; }
    void reset() noexcept;

private:
    [[nodiscard]] uint64_t service_crossbar(uint64_t arrival_cycle, uint64_t bytes);
    [[nodiscard]] uint64_t service_dram(uint32_t mc_id, uint64_t arrival_cycle, uint64_t bytes);

    const GPUConfig& config_;
    PartitionedL2Cache l2_;

    double xbar_free_cycle_ = 0.0;
    double xbar_bytes_per_cycle_ = 512.0;

    std::vector<double> mc_free_cycle_;
    double mc_bytes_per_core_cycle_ = 1.0;

    MemorySubsystemStats stats_;
};

} // namespace jpgpu
