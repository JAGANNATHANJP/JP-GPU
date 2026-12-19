/// @file memory_analysis.cpp
/// @brief Implementation of warp coalescing and shared-memory bank conflict analysis.

#include "memory/memory_analysis.hpp"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace jpgpu {

CoalescedResult coalesce_transactions(const std::vector<uint64_t>& active_addrs,
                                      uint32_t elem_bytes,
                                      uint32_t transaction_size_bytes,
                                      bool coalescing_enabled) {
    if (elem_bytes == 0 || transaction_size_bytes == 0) {
        throw std::runtime_error("coalesce_transactions: sizes must be > 0");
    }

    CoalescedResult result;
    if (active_addrs.empty()) {
        return result;
    }

    // Count unique requested bytes so broadcast reads (multiple threads reading the
    // exact same address) do not inflate bus efficiency above 100%.
    std::unordered_set<uint64_t> unique_addrs(active_addrs.begin(), active_addrs.end());
    result.useful_bytes = static_cast<uint64_t>(unique_addrs.size()) * elem_bytes;

    if (!coalescing_enabled) {
        result.transaction_addrs.reserve(active_addrs.size());
        for (uint64_t addr : active_addrs) {
            const uint64_t first_seg = addr / transaction_size_bytes;
            const uint64_t last_seg  = (addr + elem_bytes - 1u) / transaction_size_bytes;
            for (uint64_t seg = first_seg; seg <= last_seg; ++seg) {
                result.transaction_addrs.push_back(seg * transaction_size_bytes);
            }
        }
        result.num_transactions = static_cast<uint32_t>(result.transaction_addrs.size());
        result.transferred_bytes =
            static_cast<uint64_t>(result.num_transactions) * transaction_size_bytes;
        return result;
    }

    std::unordered_set<uint64_t> segments;
    segments.reserve(active_addrs.size());
    for (uint64_t addr : active_addrs) {
        const uint64_t first_seg = addr / transaction_size_bytes;
        const uint64_t last_seg  = (addr + elem_bytes - 1u) / transaction_size_bytes;
        for (uint64_t seg = first_seg; seg <= last_seg; ++seg) {
            segments.insert(seg * transaction_size_bytes);
        }
    }

    result.transaction_addrs.assign(segments.begin(), segments.end());
    std::sort(result.transaction_addrs.begin(), result.transaction_addrs.end());
    result.num_transactions = static_cast<uint32_t>(result.transaction_addrs.size());
    result.transferred_bytes =
        static_cast<uint64_t>(result.num_transactions) * transaction_size_bytes;
    return result;
}

BankConflictResult analyze_shared_bank_conflicts(const std::vector<uint64_t>& active_addrs,
                                                 uint32_t elem_bytes,
                                                 uint32_t num_banks,
                                                 uint32_t bank_width_bytes,
                                                 uint32_t access_latency_cycles,
                                                 uint32_t bank_conflict_penalty_cycles) {
    if (elem_bytes == 0 || num_banks == 0 || bank_width_bytes == 0) {
        throw std::runtime_error("analyze_shared_bank_conflicts: geometry values must be > 0");
    }

    BankConflictResult result;
    result.conflict_degree = 1u;
    result.latency_cycles = access_latency_cycles;
    result.extra_cycles = 0u;

    if (active_addrs.empty()) {
        return result;
    }

    // Track distinct bank-width words accessed per bank (same word = broadcast, no conflict).
    std::vector<std::unordered_set<uint64_t>> bank_words(num_banks);

    for (uint64_t addr : active_addrs) {
        const uint64_t first_word = addr / bank_width_bytes;
        const uint64_t last_word  = (addr + elem_bytes - 1u) / bank_width_bytes;
        for (uint64_t word = first_word; word <= last_word; ++word) {
            const uint32_t bank = static_cast<uint32_t>(word % num_banks);
            bank_words[bank].insert(word);
        }
    }

    uint32_t max_ways = 1u;
    for (const auto& words : bank_words) {
        max_ways = std::max(max_ways, static_cast<uint32_t>(words.size()));
    }

    result.conflict_degree = max_ways;
    result.extra_cycles = (max_ways - 1u) * bank_conflict_penalty_cycles;
    result.latency_cycles = access_latency_cycles + result.extra_cycles;
    return result;
}

} // namespace jpgpu
