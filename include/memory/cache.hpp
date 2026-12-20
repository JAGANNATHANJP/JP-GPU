#pragma once
/// @file cache.hpp
/// @brief Configurable set-associative LRU cache (L1 and partitioned L2).

#include "architecture/gpu_config.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace jpgpu {

/// Result of a single cache lookup/fill operation.
struct CacheAccessResult {
    bool hit           = false;
    bool dirty_evicted = false;
    uint64_t evicted_line_addr = 0;
};

/// Tag/directory-level set-associative cache modeling LRU replacement and write-back dirty state.
class SetAssociativeCache {
public:
    SetAssociativeCache(uint32_t size_kb,
                        uint32_t line_size_bytes,
                        uint32_t associativity,
                        std::string write_policy = "write_back");

    [[nodiscard]] uint32_t line_size_bytes() const noexcept { return line_size_bytes_; }
    [[nodiscard]] uint32_t associativity() const noexcept { return associativity_; }
    [[nodiscard]] uint32_t num_sets() const noexcept { return num_sets_; }
    [[nodiscard]] uint32_t offset_bits() const noexcept { return offset_bits_; }
    [[nodiscard]] uint32_t index_bits() const noexcept { return index_bits_; }

    /// Bitfield extraction helpers: [ Tag | Set Index | Block Offset ].
    [[nodiscard]] uint64_t offset(uint64_t addr) const noexcept;
    [[nodiscard]] uint64_t set_index(uint64_t addr) const noexcept;
    [[nodiscard]] uint64_t tag(uint64_t addr) const noexcept;
    [[nodiscard]] uint64_t line_addr(uint64_t addr) const noexcept;

    /// Non-mutating residency check (does not update LRU or counters).
    [[nodiscard]] bool contains(uint64_t addr) const noexcept;

    /// Probe cache for a hit (updates LRU/dirty/hits on hit; does NOT allocate on miss).
    /// Used by L1-bypass hints (CacheHint::CG / CacheHint::CS).
    [[nodiscard]] bool probe_hit(uint64_t addr, bool is_write) noexcept;

    /// Perform a cache lookup and allocate on miss using LRU replacement.
    /// If `evict_first` is true on miss (CacheHint::CS), insert as LRU victim.
    CacheAccessResult access(uint64_t addr, bool is_write, bool evict_first = false);

    [[nodiscard]] uint64_t hits() const noexcept { return hits_; }
    [[nodiscard]] uint64_t misses() const noexcept { return misses_; }
    [[nodiscard]] uint64_t dirty_evictions() const noexcept { return dirty_evictions_; }
    [[nodiscard]] double hit_rate_pct() const noexcept;

    void reset() noexcept;

private:
    struct LineEntry {
        bool     valid     = false;
        bool     dirty     = false;
        uint64_t tag       = 0;
        uint64_t last_used = 0;
    };

    uint32_t line_size_bytes_ = 128;
    uint32_t associativity_   = 4;
    uint32_t num_sets_        = 64;
    uint32_t offset_bits_     = 7;
    uint32_t index_bits_      = 6;
    uint64_t offset_mask_     = 0x7F;
    uint64_t index_mask_      = 0x3F;
    bool     write_back_      = true;

    uint64_t tick_            = 0;
    uint64_t hits_            = 0;
    uint64_t misses_          = 0;
    uint64_t dirty_evictions_ = 0;

    std::vector<LineEntry> entries_;  // flat [set_idx * associativity_ + way]
};

/// Shared L2 cache striped evenly across `num_partitions` independent slices.
class PartitionedL2Cache {
public:
    explicit PartitionedL2Cache(const L2CacheConfig& config);

    [[nodiscard]] uint32_t num_partitions() const noexcept {
        return static_cast<uint32_t>(partitions_.size());
    }
    [[nodiscard]] uint32_t line_size_bytes() const noexcept { return line_size_bytes_; }
    [[nodiscard]] uint32_t partition_of(uint64_t addr) const noexcept;

    CacheAccessResult access(uint64_t addr,
                             bool is_write,
                             uint32_t* out_partition = nullptr,
                             bool evict_first = false);

    [[nodiscard]] uint64_t hits() const noexcept;
    [[nodiscard]] uint64_t misses() const noexcept;
    [[nodiscard]] uint64_t dirty_evictions() const noexcept;
    [[nodiscard]] double hit_rate_pct() const noexcept;

    void reset() noexcept;

private:
    uint32_t line_size_bytes_ = 128;
    uint32_t offset_bits_     = 7;
    std::vector<SetAssociativeCache> partitions_;
};

} // namespace jpgpu
