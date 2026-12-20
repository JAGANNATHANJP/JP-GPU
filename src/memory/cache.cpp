/// @file cache.cpp
/// @brief Implementation of set-associative LRU cache and partitioned L2 cache.

#include "memory/cache.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <string>

namespace jpgpu {

namespace {

bool is_pow2_u32(uint32_t v) noexcept {
    return v > 0 && (v & (v - 1u)) == 0;
}

uint32_t log2_exact(uint32_t pow2) noexcept {
    return static_cast<uint32_t>(std::countr_zero(pow2));
}

} // namespace

SetAssociativeCache::SetAssociativeCache(uint32_t size_kb,
                                         uint32_t line_size_bytes,
                                         uint32_t associativity,
                                         std::string write_policy)
    : line_size_bytes_(line_size_bytes)
    , associativity_(associativity)
    , write_back_(write_policy == "write_back")
{
    if (size_kb == 0 || associativity == 0 || !is_pow2_u32(line_size_bytes)) {
        throw std::runtime_error("SetAssociativeCache: invalid size, associativity, or line size");
    }
    const uint64_t total_bytes = static_cast<uint64_t>(size_kb) * 1024ULL;
    const uint64_t set_bytes = static_cast<uint64_t>(line_size_bytes) * associativity;
    if (total_bytes < set_bytes || (total_bytes % set_bytes) != 0) {
        throw std::runtime_error("SetAssociativeCache: size_bytes not divisible by line_size * assoc");
    }

    const uint64_t sets_u64 = total_bytes / set_bytes;
    if (sets_u64 > UINT32_MAX || !is_pow2_u32(static_cast<uint32_t>(sets_u64))) {
        throw std::runtime_error(
            "SetAssociativeCache: num_sets (" + std::to_string(sets_u64) + ") must be a power of 2");
    }

    num_sets_ = static_cast<uint32_t>(sets_u64);
    offset_bits_ = log2_exact(line_size_bytes_);
    index_bits_ = log2_exact(num_sets_);
    offset_mask_ = (1ULL << offset_bits_) - 1ULL;
    index_mask_ = (1ULL << index_bits_) - 1ULL;
    entries_.resize(static_cast<size_t>(num_sets_) * associativity_);
}

uint64_t SetAssociativeCache::offset(uint64_t addr) const noexcept {
    return addr & offset_mask_;
}

uint64_t SetAssociativeCache::set_index(uint64_t addr) const noexcept {
    return (addr >> offset_bits_) & index_mask_;
}

uint64_t SetAssociativeCache::tag(uint64_t addr) const noexcept {
    return addr >> (offset_bits_ + index_bits_);
}

uint64_t SetAssociativeCache::line_addr(uint64_t addr) const noexcept {
    return addr & ~offset_mask_;
}

bool SetAssociativeCache::contains(uint64_t addr) const noexcept {
    const uint64_t set_idx = set_index(addr);
    const uint64_t req_tag = tag(addr);
    const size_t base = static_cast<size_t>(set_idx) * associativity_;
    for (uint32_t way = 0; way < associativity_; ++way) {
        const LineEntry& e = entries_[base + way];
        if (e.valid && e.tag == req_tag) {
            return true;
        }
    }
    return false;
}

bool SetAssociativeCache::probe_hit(uint64_t addr, bool is_write) noexcept {
    const uint64_t set_idx = set_index(addr);
    const uint64_t req_tag = tag(addr);
    const size_t base = static_cast<size_t>(set_idx) * associativity_;
    for (uint32_t way = 0; way < associativity_; ++way) {
        LineEntry& e = entries_[base + way];
        if (e.valid && e.tag == req_tag) {
            ++tick_;
            e.last_used = tick_;
            if (is_write && write_back_) {
                e.dirty = true;
            }
            ++hits_;
            return true;
        }
    }
    return false;
}

CacheAccessResult SetAssociativeCache::access(uint64_t addr, bool is_write, bool evict_first) {
    const uint64_t set_idx = set_index(addr);
    const uint64_t req_tag = tag(addr);
    const size_t base = static_cast<size_t>(set_idx) * associativity_;

    ++tick_;

    // 1. Lookup across ways.
    for (uint32_t way = 0; way < associativity_; ++way) {
        LineEntry& e = entries_[base + way];
        if (e.valid && e.tag == req_tag) {
            e.last_used = tick_;
            if (is_write && write_back_) {
                e.dirty = true;
            }
            ++hits_;
            return CacheAccessResult{true, false, 0};
        }
    }

    // 2. Miss: pick invalid way first, otherwise least-recently-used way.
    ++misses_;
    uint32_t victim_way = 0;
    uint64_t oldest_tick = UINT64_MAX;
    for (uint32_t way = 0; way < associativity_; ++way) {
        const LineEntry& e = entries_[base + way];
        if (!e.valid) {
            victim_way = way;
            break;
        }
        if (e.last_used < oldest_tick) {
            oldest_tick = e.last_used;
            victim_way = way;
        }
    }

    CacheAccessResult res;
    res.hit = false;
    LineEntry& victim = entries_[base + victim_way];
    if (victim.valid && victim.dirty && write_back_) {
        res.dirty_evicted = true;
        res.evicted_line_addr =
            ((victim.tag << index_bits_) | set_idx) << offset_bits_;
        ++dirty_evictions_;
    }

    victim.valid = true;
    victim.dirty = (is_write && write_back_);
    victim.tag = req_tag;
    victim.last_used = evict_first ? 0ULL : tick_;
    return res;
}

double SetAssociativeCache::hit_rate_pct() const noexcept {
    const uint64_t total = hits_ + misses_;
    if (total == 0) {
        return 0.0;
    }
    return (static_cast<double>(hits_) / static_cast<double>(total)) * 100.0;
}

void SetAssociativeCache::reset() noexcept {
    tick_ = 0;
    hits_ = 0;
    misses_ = 0;
    dirty_evictions_ = 0;
    std::fill(entries_.begin(), entries_.end(), LineEntry{});
}

PartitionedL2Cache::PartitionedL2Cache(const L2CacheConfig& config)
    : line_size_bytes_(config.line_size_bytes)
{
    if (config.num_partitions == 0 || (config.size_kb % config.num_partitions) != 0) {
        throw std::runtime_error(
            "PartitionedL2Cache: size_kb must be evenly divisible by num_partitions");
    }
    if (!is_pow2_u32(config.line_size_bytes)) {
        throw std::runtime_error("PartitionedL2Cache: line_size_bytes must be a power of 2");
    }
    offset_bits_ = log2_exact(config.line_size_bytes);
    const uint32_t kb_per_part = config.size_kb / config.num_partitions;
    partitions_.reserve(config.num_partitions);
    for (uint32_t i = 0; i < config.num_partitions; ++i) {
        partitions_.emplace_back(
            kb_per_part, config.line_size_bytes, config.associativity, config.write_policy);
    }
}

uint32_t PartitionedL2Cache::partition_of(uint64_t addr) const noexcept {
    const uint64_t line_idx = addr >> offset_bits_;
    return static_cast<uint32_t>(line_idx % partitions_.size());
}

CacheAccessResult PartitionedL2Cache::access(uint64_t addr,
                                             bool is_write,
                                             uint32_t* out_partition,
                                             bool evict_first) {
    const uint32_t part = partition_of(addr);
    if (out_partition != nullptr) {
        *out_partition = part;
    }
    return partitions_[part].access(addr, is_write, evict_first);
}

uint64_t PartitionedL2Cache::hits() const noexcept {
    uint64_t total = 0;
    for (const auto& p : partitions_) {
        total += p.hits();
    }
    return total;
}

uint64_t PartitionedL2Cache::misses() const noexcept {
    uint64_t total = 0;
    for (const auto& p : partitions_) {
        total += p.misses();
    }
    return total;
}

uint64_t PartitionedL2Cache::dirty_evictions() const noexcept {
    uint64_t total = 0;
    for (const auto& p : partitions_) {
        total += p.dirty_evictions();
    }
    return total;
}

double PartitionedL2Cache::hit_rate_pct() const noexcept {
    const uint64_t h = hits();
    const uint64_t total = h + misses();
    if (total == 0) {
        return 0.0;
    }
    return (static_cast<double>(h) / static_cast<double>(total)) * 100.0;
}

void PartitionedL2Cache::reset() noexcept {
    for (auto& p : partitions_) {
        p.reset();
    }
}

} // namespace jpgpu
