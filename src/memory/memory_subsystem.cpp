/// @file memory_subsystem.cpp
/// @brief Implementation of shared L2, crossbar, and DDR memory-controller timing.

#include "memory/memory_subsystem.hpp"
#include "memory/memory_analysis.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace jpgpu {

MemorySubsystem::MemorySubsystem(const GPUConfig& config)
    : config_(config)
    , l2_(config.l2_cache)
    , xbar_bytes_per_cycle_(std::max(1.0, static_cast<double>(config.interconnect.bandwidth_bytes_per_cycle)))
    , mc_free_cycle_(std::max(1u, config.global_memory.num_memory_controllers), 0.0)
{
    // Per-controller peak bandwidth in bytes per core cycle:
    //   (bus_width_bits / 8) * transfers_per_clock * (mem_clock_mhz / core_clock_mhz)
    const double bus_bytes = static_cast<double>(config.global_memory.memory_bus_width_bits) / 8.0;
    const double transfers = static_cast<double>(std::max(1u, config.global_memory.transfers_per_clock));
    const double clock_ratio =
        static_cast<double>(config.clock.memory_clock_mhz) /
        static_cast<double>(std::max(1u, config.clock.core_clock_mhz));
    mc_bytes_per_core_cycle_ = std::max(1e-6, bus_bytes * transfers * clock_ratio);
}

uint64_t MemorySubsystem::service_crossbar(uint64_t arrival_cycle, uint64_t bytes) {
    const double start = std::max(static_cast<double>(arrival_cycle), xbar_free_cycle_);
    const double service = static_cast<double>(bytes) / xbar_bytes_per_cycle_;
    const double finish = start + service;
    xbar_free_cycle_ = finish;
    return static_cast<uint64_t>(std::ceil(finish)) + config_.interconnect.latency_cycles;
}

uint64_t MemorySubsystem::service_dram(uint32_t mc_id, uint64_t arrival_cycle, uint64_t bytes) {
    const uint32_t idx = mc_id % static_cast<uint32_t>(mc_free_cycle_.size());
    const double start = std::max(static_cast<double>(arrival_cycle), mc_free_cycle_[idx]);
    const double service = static_cast<double>(bytes) / mc_bytes_per_core_cycle_;
    const double finish = start + service;
    mc_free_cycle_[idx] = finish;
    stats_.dram_requests += 1;
    stats_.dram_bytes_transferred += bytes;
    return static_cast<uint64_t>(std::ceil(finish)) + config_.global_memory.dram_latency_cycles;
}

uint32_t MemorySubsystem::access_global_warp(SetAssociativeCache& l1_cache,
                                             const std::vector<uint64_t>& active_addrs,
                                             uint32_t elem_bytes,
                                             bool is_write,
                                             uint64_t issue_cycle) {
    if (active_addrs.empty()) {
        return config_.l1_cache.hit_latency_cycles;
    }

    const CoalescedResult coal = coalesce_transactions(
        active_addrs,
        elem_bytes,
        config_.global_memory.transaction_size_bytes,
        config_.global_memory.coalescing_enabled);

    stats_.global_transactions += coal.num_transactions;
    stats_.global_useful_bytes += coal.useful_bytes;
    stats_.global_transferred_bytes += coal.transferred_bytes;

    // Deduplicate 128B cache-line fills within the same warp instruction so a cold
    // coalesced load (4x 32B sectors in 1 cache line) records 1 real line miss,
    // rather than 1 miss + 3 artificial intra-warp hits.
    std::vector<uint64_t> unique_lines;
    std::unordered_set<uint64_t> seen_lines;
    unique_lines.reserve(coal.transaction_addrs.size());
    for (uint64_t tx_addr : coal.transaction_addrs) {
        const uint64_t line = l1_cache.line_addr(tx_addr);
        if (seen_lines.insert(line).second) {
            unique_lines.push_back(line);
        }
    }

    const uint64_t line_bytes = l1_cache.line_size_bytes();
    uint64_t max_ready_cycle = issue_cycle + std::max(1u, config_.l1_cache.hit_latency_cycles);

    for (uint64_t line : unique_lines) {
        const CacheAccessResult l1_res = l1_cache.access(line, is_write);
        if (l1_res.hit) {
            stats_.l1_hits += 1;
            continue;
        }

        stats_.l1_misses += 1;

        // Fire-and-forget dirty write-back of evicted L1 line to L2.
        if (l1_res.dirty_evicted) {
            (void)service_crossbar(issue_cycle, line_bytes);
            uint32_t wb_part = 0;
            const CacheAccessResult wb_l2 = l2_.access(l1_res.evicted_line_addr, true, &wb_part);
            if (!wb_l2.hit && wb_l2.dirty_evicted) {
                (void)service_dram(wb_part, issue_cycle, line_bytes);
            }
        }

        // Request travels L1 -> crossbar -> L2 partition.
        const uint64_t l2_arrival = service_crossbar(issue_cycle + config_.l1_cache.hit_latency_cycles, line_bytes);
        uint32_t l2_part = 0;
        const CacheAccessResult l2_res = l2_.access(line, is_write, &l2_part);

        if (l2_res.hit) {
            stats_.l2_hits += 1;
            max_ready_cycle = std::max(max_ready_cycle, l2_arrival + config_.l2_cache.hit_latency_cycles);
            continue;
        }

        stats_.l2_misses += 1;
        if (l2_res.dirty_evicted) {
            (void)service_dram(l2_part, l2_arrival, line_bytes);
        }

        // Miss goes L2 partition -> DDR memory controller -> DRAM.
        const uint64_t dram_arrival = l2_arrival + config_.l2_cache.hit_latency_cycles;
        const uint64_t dram_ready = service_dram(l2_part, dram_arrival, line_bytes);
        max_ready_cycle = std::max(max_ready_cycle, dram_ready);
    }

    return static_cast<uint32_t>(std::max<uint64_t>(1u, max_ready_cycle - issue_cycle));
}

uint32_t MemorySubsystem::access_shared_warp(const std::vector<uint64_t>& active_addrs,
                                             uint32_t elem_bytes) {
    const BankConflictResult bc = analyze_shared_bank_conflicts(
        active_addrs,
        elem_bytes,
        config_.shared_memory.num_banks,
        config_.shared_memory.bank_width_bytes,
        config_.shared_memory.access_latency_cycles,
        config_.shared_memory.bank_conflict_penalty_cycles);

    stats_.shared_accesses += 1;
    if (bc.conflict_degree > 1u) {
        stats_.shared_bank_conflicts += 1;
        stats_.shared_conflict_cycles += bc.extra_cycles;
    }
    return bc.latency_cycles;
}

void MemorySubsystem::reset() noexcept {
    l2_.reset();
    xbar_free_cycle_ = 0.0;
    std::fill(mc_free_cycle_.begin(), mc_free_cycle_.end(), 0.0);
    stats_ = MemorySubsystemStats{};
}

} // namespace jpgpu
