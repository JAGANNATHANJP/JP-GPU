/// @file memory_subsystem.cpp
/// @brief Implementation of L1/L2 MSHRs, cache hints, crossbar, and HBM/DDR row-buffer DRAM.

#include "memory/memory_subsystem.hpp"
#include "memory/memory_analysis.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace jpgpu {

MemorySubsystem::MemorySubsystem(const GPUConfig& config)
    : config_(config)
    , l2_(config.l2_cache)
    , xbar_bytes_per_cycle_(std::max(1.0, static_cast<double>(config.interconnect.bandwidth_bytes_per_cycle)))
    , mcs_(std::max(1u, config.global_memory.num_memory_controllers))
    , l1_mshrs_(std::max(1u, config.compute.num_compute_units))
    , l2_mshrs_(std::max(1u, config.l2_cache.num_partitions))
{
    // Per-controller peak bandwidth in bytes per core cycle:
    //   (bus_width_bits / 8) * transfers_per_clock * (mem_clock_mhz / core_clock_mhz)
    const double bus_bytes = static_cast<double>(config.global_memory.memory_bus_width_bits) / 8.0;
    const double transfers = static_cast<double>(std::max(1u, config.global_memory.transfers_per_clock));
    const double clock_ratio =
        static_cast<double>(config.clock.memory_clock_mhz) /
        static_cast<double>(std::max(1u, config.clock.core_clock_mhz));
    mc_bytes_per_core_cycle_ = std::max(1e-6, bus_bytes * transfers * clock_ratio);

    const uint32_t banks = std::max(1u, config.global_memory.banks_per_mc);
    for (auto& mc : mcs_) {
        mc.banks.resize(banks);
    }
}

void MemorySubsystem::retire_mshrs(std::vector<MshrEntry>& table, uint64_t cycle) noexcept {
    table.erase(
        std::remove_if(table.begin(), table.end(),
                       [cycle](const MshrEntry& e) { return e.ready_cycle <= cycle; }),
        table.end());
}

const MemorySubsystem::MshrEntry* MemorySubsystem::find_mshr(
    const std::vector<MshrEntry>& table,
    uint64_t line_addr) noexcept {
    for (const auto& e : table) {
        if (e.line_addr == line_addr) {
            return &e;
        }
    }
    return nullptr;
}

uint64_t MemorySubsystem::service_crossbar(uint64_t arrival_cycle, uint64_t bytes) {
    const double start = std::max(static_cast<double>(arrival_cycle), xbar_free_cycle_);
    const double service = static_cast<double>(bytes) / xbar_bytes_per_cycle_;
    const double finish = start + service;
    xbar_free_cycle_ = finish;
    return static_cast<uint64_t>(std::ceil(finish)) + config_.interconnect.latency_cycles;
}

uint64_t MemorySubsystem::service_dram(uint32_t mc_id,
                                       uint64_t arrival_cycle,
                                       uint64_t bytes,
                                       uint64_t line_addr,
                                       bool is_write) {
    const uint32_t idx = mc_id % static_cast<uint32_t>(mcs_.size());
    DramMcState& mc = mcs_[idx];

    stats_.dram_requests += 1;
    stats_.dram_bytes_transferred += bytes;

    if (!config_.global_memory.row_buffer_enabled) {
        // Exact v1.0 flat-latency queuing model.
        const double start = std::max(static_cast<double>(arrival_cycle), mc.free_cycle);
        const double service = static_cast<double>(bytes) / mc_bytes_per_core_cycle_;
        const double finish = start + service;
        mc.free_cycle = finish;
        return static_cast<uint64_t>(std::ceil(finish)) + config_.global_memory.dram_latency_cycles;
    }

    // Open-page HBM-style bank + row-buffer DRAM timing.
    const uint64_t row_bytes = std::max<uint64_t>(1u, config_.global_memory.row_size_bytes);
    const uint64_t num_banks = std::max<uint64_t>(1u, mc.banks.size());
    const uint64_t row_index_global = line_addr / row_bytes;
    const uint64_t bank_idx = row_index_global % num_banks;
    const uint64_t row_id = row_index_global / num_banks;
    DramBankState& bank = mc.banks[bank_idx];

    const uint64_t rw_penalty =
        (mc.has_last_op && mc.last_was_write != is_write)
            ? config_.global_memory.rw_turnaround_cycles
            : 0ULL;
    if (rw_penalty > 0) {
        stats_.dram_rw_turnarounds += 1;
    }

    // Bank-pipelined open-page HBM timing:
    // 1. Bank command (PRE/ACT/CAS) runs in parallel with other banks (preserves BLP).
    const uint64_t bank_start = std::max(arrival_cycle, bank.free_cycle);

    uint64_t cmd_lat = 0;
    if (!bank.row_open) {
        stats_.dram_row_empty += 1;
        cmd_lat = config_.global_memory.t_rcd_cycles + config_.global_memory.t_cas_cycles;
    } else if (bank.open_row_id == row_id) {
        stats_.dram_row_hits += 1;
        cmd_lat = config_.global_memory.t_cas_cycles;
    } else {
        stats_.dram_row_misses += 1;
        cmd_lat = config_.global_memory.t_rp_cycles +
                  config_.global_memory.t_rcd_cycles +
                  config_.global_memory.t_cas_cycles;
    }

    bank.row_open = true;
    bank.open_row_id = row_id;
    const uint64_t data_ready_from_bank = bank_start + cmd_lat;
    bank.free_cycle = data_ready_from_bank;

    // 2. Shared DQ data bus is occupied only for the burst transfer (+ RW turnaround).
    const double bus_start = std::max(static_cast<double>(data_ready_from_bank), mc.free_cycle) +
                             static_cast<double>(rw_penalty);
    const double service = static_cast<double>(bytes) / mc_bytes_per_core_cycle_;
    const double bus_finish = bus_start + service;
    mc.free_cycle = bus_finish;
    mc.has_last_op = true;
    mc.last_was_write = is_write;

    return static_cast<uint64_t>(std::ceil(bus_finish)) +
           config_.global_memory.dram_base_latency_cycles;
}

GlobalAccessResult MemorySubsystem::try_access_global_warp(
    SetAssociativeCache& l1_cache,
    uint32_t sm_id,
    const std::vector<uint64_t>& active_addrs,
    uint32_t elem_bytes,
    bool is_write,
    uint64_t issue_cycle,
    CacheHint hint) {
    if (sm_id >= l1_mshrs_.size()) {
        throw std::runtime_error("MemorySubsystem: sm_id out of bounds: " + std::to_string(sm_id));
    }

    if (active_addrs.empty()) {
        return GlobalAccessResult{true, std::max(1u, config_.l1_cache.hit_latency_cycles), false};
    }

    const CoalescedResult coal = coalesce_transactions(
        active_addrs,
        elem_bytes,
        config_.global_memory.transaction_size_bytes,
        config_.global_memory.coalescing_enabled);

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

    const bool use_l1_mshr = config_.l1_cache.mshr_enabled;
    const bool use_l2_mshr = config_.l2_cache.mshr_enabled;
    auto& sm_mshrs = l1_mshrs_[sm_id];

    // Zero-side-effect L1 MSHR capacity check before mutating cache or traffic counters.
    if (use_l1_mshr) {
        retire_mshrs(sm_mshrs, issue_cycle);
        size_t new_misses = 0;
        for (uint64_t line : unique_lines) {
            if (find_mshr(sm_mshrs, line) != nullptr) {
                continue;
            }
            if (l1_cache.contains(line)) {
                continue;
            }
            ++new_misses;
        }
        // Forward-progress guard: allow admission if the SM's MSHR table is currently empty
        // even when a single warp touches more unique lines than mshr_entries.
        if (!sm_mshrs.empty() &&
            sm_mshrs.size() + new_misses > config_.l1_cache.mshr_entries) {
            stats_.l1_mshr_full_stalls += 1;
            return GlobalAccessResult{false, 0u, true};
        }
    }

    stats_.global_transactions += coal.num_transactions;
    stats_.global_useful_bytes += coal.useful_bytes;
    stats_.global_transferred_bytes += coal.transferred_bytes;

    const uint64_t line_bytes = l1_cache.line_size_bytes();
    const bool bypass_l1 = (hint == CacheHint::CG || hint == CacheHint::CS);
    const bool l2_evict_first = (hint == CacheHint::CS);
    uint64_t max_ready_cycle = issue_cycle + std::max(1u, config_.l1_cache.hit_latency_cycles);

    for (uint64_t line : unique_lines) {
        // Check active L1 MSHRs BEFORE L1 tag lookup so subsequent warps touching an
        // in-flight line properly merge and wait for DRAM rather than seeing a fake hit.
        if (use_l1_mshr) {
            if (const MshrEntry* existing = find_mshr(sm_mshrs, line)) {
                stats_.l1_misses += 1;
                stats_.l1_mshr_merges += 1;
                max_ready_cycle = std::max(max_ready_cycle, existing->ready_cycle);
                continue;
            }
        }

        if (bypass_l1) {
            if (l1_cache.probe_hit(line, is_write)) {
                stats_.l1_hits += 1;
                continue;
            }
            stats_.l1_misses += 1;
        } else {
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
                if (wb_l2.hit) {
                    stats_.l2_wb_hits += 1;
                } else {
                    stats_.l2_wb_misses += 1;
                    if (wb_l2.dirty_evicted) {
                        (void)service_dram(wb_part, issue_cycle, line_bytes,
                                           wb_l2.evicted_line_addr, true);
                    }
                }
            }
        }

        // Request travels L1 -> crossbar -> L2 partition.
        uint64_t l2_arrival = service_crossbar(
            issue_cycle + config_.l1_cache.hit_latency_cycles, line_bytes);
        const uint32_t l2_part_hint = l2_.partition_of(line);
        uint64_t line_ready_cycle = l2_arrival + config_.l2_cache.hit_latency_cycles;

        bool l2_merged = false;
        if (use_l2_mshr) {
            auto& part_mshrs = l2_mshrs_[l2_part_hint];
            retire_mshrs(part_mshrs, l2_arrival);
            if (const MshrEntry* existing = find_mshr(part_mshrs, line)) {
                stats_.l2_misses += 1;
                stats_.l2_demand_misses += 1;
                stats_.l2_mshr_merges += 1;
                line_ready_cycle = existing->ready_cycle;
                l2_merged = true;
            } else if (part_mshrs.size() >= config_.l2_cache.mshr_entries_per_partition) {
                uint64_t earliest = UINT64_MAX;
                for (const auto& e : part_mshrs) {
                    earliest = std::min(earliest, e.ready_cycle);
                }
                if (earliest != UINT64_MAX && earliest > l2_arrival) {
                    l2_arrival = earliest;
                }
                retire_mshrs(part_mshrs, l2_arrival);
                stats_.l2_mshr_full_stalls += 1;
            }
        }

        if (!l2_merged) {
            uint32_t l2_part = 0;
            const CacheAccessResult l2_res = l2_.access(line, is_write, &l2_part, l2_evict_first);
            if (l2_res.hit) {
                stats_.l2_hits += 1;
                stats_.l2_demand_hits += 1;
                line_ready_cycle = l2_arrival + config_.l2_cache.hit_latency_cycles;
            } else {
                stats_.l2_misses += 1;
                stats_.l2_demand_misses += 1;
                if (l2_res.dirty_evicted) {
                    (void)service_dram(l2_part, l2_arrival, line_bytes,
                                       l2_res.evicted_line_addr, true);
                }
                // Fill read from DRAM (write-allocate brings line in before modifying).
                const uint64_t dram_arrival = l2_arrival + config_.l2_cache.hit_latency_cycles;
                line_ready_cycle = service_dram(l2_part, dram_arrival, line_bytes, line, false);
                if (use_l2_mshr) {
                    l2_mshrs_[l2_part].push_back(MshrEntry{line, line_ready_cycle});
                }
            }
        }

        if (use_l1_mshr) {
            sm_mshrs.push_back(MshrEntry{line, line_ready_cycle});
        }
        max_ready_cycle = std::max(max_ready_cycle, line_ready_cycle);
    }

    const uint32_t latency = static_cast<uint32_t>(std::max<uint64_t>(1u, max_ready_cycle - issue_cycle));
    return GlobalAccessResult{true, latency, false};
}

uint32_t MemorySubsystem::access_global_warp(SetAssociativeCache& l1_cache,
                                             const std::vector<uint64_t>& active_addrs,
                                             uint32_t elem_bytes,
                                             bool is_write,
                                             uint64_t issue_cycle,
                                             uint32_t sm_id,
                                             CacheHint hint) {
    const GlobalAccessResult res = try_access_global_warp(
        l1_cache, sm_id, active_addrs, elem_bytes, is_write, issue_cycle, hint);
    return res.accepted ? res.latency_cycles : 1u;
}

GlobalAccessResult MemorySubsystem::try_access_atomic_warp(
    SetAssociativeCache& l1_cache,
    uint32_t sm_id,
    const std::vector<uint64_t>& active_addrs,
    uint64_t issue_cycle) {
    if (active_addrs.empty()) {
        return GlobalAccessResult{true, 1u, false};
    }

    // Bypass L1 allocation (CG semantics) and charge intra-warp same-address RMW serialization.
    const GlobalAccessResult gres = try_access_global_warp(
        l1_cache, sm_id, active_addrs, 4u, /*is_write=*/true, issue_cycle, CacheHint::CG);
    if (!gres.accepted) {
        return gres;
    }

    std::unordered_map<uint64_t, uint32_t> addr_counts;
    addr_counts.reserve(active_addrs.size());
    uint32_t max_contend = 1;
    for (uint64_t a : active_addrs) {
        const uint32_t c = ++addr_counts[a];
        if (c > max_contend) {
            max_contend = c;
        }
    }

    const uint32_t extra = (max_contend > 1u) ? (max_contend - 1u) : 0u;
    stats_.atomic_ops += active_addrs.size();
    stats_.atomic_contention_cycles += extra;
    return GlobalAccessResult{true, gres.latency_cycles + extra, false};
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
    for (auto& mc : mcs_) {
        mc.free_cycle = 0.0;
        mc.has_last_op = false;
        mc.last_was_write = false;
        std::fill(mc.banks.begin(), mc.banks.end(), DramBankState{});
    }
    for (auto& tbl : l1_mshrs_) {
        tbl.clear();
    }
    for (auto& tbl : l2_mshrs_) {
        tbl.clear();
    }
    stats_ = MemorySubsystemStats{};
}

} // namespace jpgpu
