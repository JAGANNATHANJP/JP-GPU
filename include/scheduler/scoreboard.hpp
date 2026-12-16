#pragma once
/// @file scoreboard.hpp
/// @brief Per-warp register scoreboard tracking RAW and WAW data hazards.

#include "compute/instruction.hpp"

#include <cstdint>
#include <vector>

namespace jpgpu {

/// Tracks in-flight register writes per warp by storing the cycle at which
/// each 32-bit register slot completes writeback and becomes ready.
class Scoreboard {
public:
    Scoreboard(uint32_t num_warps, uint32_t regs_per_thread, bool enabled = true);

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] uint32_t num_warps() const noexcept { return num_warps_; }
    [[nodiscard]] uint32_t regs_per_thread() const noexcept { return regs_per_thread_; }

    /// Return true if all source registers (RAW) and destination registers (WAW)
    /// required by `inst` have ready_cycle <= `current_cycle`.
    [[nodiscard]] bool is_ready(uint32_t warp_id,
                                const Instruction& inst,
                                uint64_t current_cycle) const;

    /// Reserve all destination registers written by `inst` (expanding 64-bit pairs
    /// into {r, r+1}) until `ready_cycle`.
    void reserve(uint32_t warp_id, const Instruction& inst, uint64_t ready_cycle);

    /// Query when a specific 32-bit register slot becomes ready (0 if already free).
    [[nodiscard]] uint64_t register_ready_cycle(uint32_t warp_id, uint16_t reg) const;

    /// Clear all pending reservations for one warp or the whole SM.
    void clear_warp(uint32_t warp_id);
    void reset() noexcept;

private:
    void check_indices(uint32_t warp_id, uint16_t reg) const;

    uint32_t num_warps_ = 0;
    uint32_t regs_per_thread_ = 0;
    bool enabled_ = true;
    std::vector<uint64_t> ready_cycles_;
};

} // namespace jpgpu
