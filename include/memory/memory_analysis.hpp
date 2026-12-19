#pragma once
/// @file memory_analysis.hpp
/// @brief Warp global-memory transaction coalescing and shared-memory bank conflict analyzers.

#include <cstdint>
#include <vector>

namespace jpgpu {

/// Result of coalescing a warp's active global-memory accesses into aligned transactions.
struct CoalescedResult {
    std::vector<uint64_t> transaction_addrs;  // sorted aligned transaction base addresses
    uint32_t num_transactions  = 0;
    uint64_t useful_bytes      = 0;
    uint64_t transferred_bytes = 0;

    [[nodiscard]] double efficiency_pct() const noexcept {
        if (transferred_bytes == 0) {
            return 0.0;
        }
        return (static_cast<double>(useful_bytes) /
                static_cast<double>(transferred_bytes)) * 100.0;
    }
};

/// Result of analyzing bank conflicts for a warp's shared-memory instruction.
struct BankConflictResult {
    uint32_t conflict_degree = 1;  // 1 = conflict-free (or broadcast); k = k-way conflict
    uint32_t latency_cycles  = 1;
    uint32_t extra_cycles    = 0;  // (conflict_degree - 1) * bank_conflict_penalty_cycles
};

/// Coalesce active thread global-memory byte addresses into aligned transactions.
/// If `coalescing_enabled` is false, each active thread emits its own transaction(s).
[[nodiscard]] CoalescedResult coalesce_transactions(
    const std::vector<uint64_t>& active_addrs,
    uint32_t elem_bytes,
    uint32_t transaction_size_bytes,
    bool coalescing_enabled);

/// Analyze shared-memory bank conflicts across active threads in a warp.
/// Supports read broadcast (multiple threads reading the exact same bank word = no conflict).
[[nodiscard]] BankConflictResult analyze_shared_bank_conflicts(
    const std::vector<uint64_t>& active_addrs,
    uint32_t elem_bytes,
    uint32_t num_banks,
    uint32_t bank_width_bytes,
    uint32_t access_latency_cycles,
    uint32_t bank_conflict_penalty_cycles);

} // namespace jpgpu
