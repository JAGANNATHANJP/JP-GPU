#pragma once
/// @file memory_subsystem.hpp
/// @brief Shared L2 cache, finite MSHRs, crossbar serialization, and HBM/DDR DRAM controller.

#include "architecture/gpu_config.hpp"
#include "compute/instruction.hpp"
#include "memory/cache.hpp"

#include <cstdint>
#include <vector>

namespace jpgpu {

/// Result of attempting a global-memory warp access (supports MSHR full backpressure).
struct GlobalAccessResult {
    bool     accepted       = true;
    uint32_t latency_cycles = 0;
    bool     mshr_full      = false;
};

/// Aggregate counters reported by the shared memory subsystem (L1/L2/MSHR/crossbar/DRAM).
struct MemorySubsystemStats {
    uint64_t global_transactions       = 0;
    uint64_t global_useful_bytes       = 0;
    uint64_t global_transferred_bytes  = 0;

    uint64_t l1_hits                   = 0;
    uint64_t l1_misses                 = 0;
    uint64_t l1_mshr_merges            = 0;
    uint64_t l1_mshr_full_stalls       = 0;

    // Legacy totals (equal to demand L2 hits/misses for v1.0 compatibility).
    uint64_t l2_hits                   = 0;
    uint64_t l2_misses                 = 0;
    // Split demand vs. dirty-eviction write-back L2 counters.
    uint64_t l2_demand_hits            = 0;
    uint64_t l2_demand_misses          = 0;
    uint64_t l2_wb_hits                = 0;
    uint64_t l2_wb_misses              = 0;
    uint64_t l2_mshr_merges            = 0;
    uint64_t l2_mshr_full_stalls       = 0;

    uint64_t dram_requests             = 0;
    uint64_t dram_bytes_transferred    = 0;
    uint64_t dram_row_hits             = 0;
    uint64_t dram_row_misses           = 0;
    uint64_t dram_row_empty            = 0;
    uint64_t dram_rw_turnarounds       = 0;

    uint64_t shared_accesses           = 0;
    uint64_t shared_bank_conflicts     = 0;
    uint64_t shared_conflict_cycles    = 0;

    uint64_t atomic_ops                = 0;
    uint64_t atomic_contention_cycles  = 0;
};

/// Shared on-chip crossbar, partitioned L2 cache, MSHR tables, and HBM/DDR memory controllers.
class MemorySubsystem {
public:
    explicit MemorySubsystem(const GPUConfig& config);

    /// Attempt to issue a warp's global-memory instruction with finite MSHR admission check,
    /// cache allocation hints (CA/CG/CS), crossbar queuing, and row-buffer DRAM timing.
    /// When `accepted == false` (`mshr_full == true`), no cache or traffic counters are mutated.
    [[nodiscard]] GlobalAccessResult try_access_global_warp(
        SetAssociativeCache& l1_cache,
        uint32_t sm_id,
        const std::vector<uint64_t>& active_addrs,
        uint32_t elem_bytes,
        bool is_write,
        uint64_t issue_cycle,
        CacheHint hint = CacheHint::CA);

    /// Backward-compatible wrapper returning worst-case latency (cycles).
    [[nodiscard]] uint32_t access_global_warp(
        SetAssociativeCache& l1_cache,
        const std::vector<uint64_t>& active_addrs,
        uint32_t elem_bytes,
        bool is_write,
        uint64_t issue_cycle,
        uint32_t sm_id = 0,
        CacheHint hint = CacheHint::CA);

    /// Resolve a warp's global atomic RMW (bypasses L1 allocation, serialized in L2).
    /// Charges (max_same_addr_lanes - 1) extra cycles for intra-warp address contention.
    [[nodiscard]] GlobalAccessResult try_access_atomic_warp(
        SetAssociativeCache& l1_cache,
        uint32_t sm_id,
        const std::vector<uint64_t>& active_addrs,
        uint64_t issue_cycle);

    /// Resolve a warp's shared-memory instruction with 32-bank conflict accounting.
    [[nodiscard]] uint32_t access_shared_warp(const std::vector<uint64_t>& active_addrs,
                                              uint32_t elem_bytes);

    [[nodiscard]] const PartitionedL2Cache& l2() const noexcept { return l2_; }
    [[nodiscard]] const MemorySubsystemStats& stats() const noexcept { return stats_; }
    void reset() noexcept;

private:
    struct MshrEntry {
        uint64_t line_addr   = 0;
        uint64_t ready_cycle = 0;
    };

    struct DramBankState {
        bool     row_open    = false;
        uint64_t open_row_id = 0;
        uint64_t free_cycle  = 0;
    };

    struct DramMcState {
        double free_cycle     = 0.0;
        bool   has_last_op    = false;
        bool   last_was_write = false;
        std::vector<DramBankState> banks;
    };

    static void retire_mshrs(std::vector<MshrEntry>& table, uint64_t cycle) noexcept;
    [[nodiscard]] static const MshrEntry* find_mshr(const std::vector<MshrEntry>& table,
                                                    uint64_t line_addr) noexcept;

    [[nodiscard]] uint64_t service_crossbar(uint64_t arrival_cycle, uint64_t bytes);
    [[nodiscard]] uint64_t service_dram(uint32_t mc_id,
                                        uint64_t arrival_cycle,
                                        uint64_t bytes,
                                        uint64_t line_addr,
                                        bool is_write);

    const GPUConfig& config_;
    PartitionedL2Cache l2_;

    double xbar_free_cycle_ = 0.0;
    double xbar_bytes_per_cycle_ = 512.0;

    std::vector<DramMcState> mcs_;
    double mc_bytes_per_core_cycle_ = 1.0;

    std::vector<std::vector<MshrEntry>> l1_mshrs_;
    std::vector<std::vector<MshrEntry>> l2_mshrs_;

    MemorySubsystemStats stats_;
};

} // namespace jpgpu
