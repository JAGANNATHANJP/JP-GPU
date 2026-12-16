/// @file scoreboard.cpp
/// @brief Implementation of per-warp register scoreboard.

#include "scheduler/scoreboard.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace jpgpu {

Scoreboard::Scoreboard(uint32_t num_warps, uint32_t regs_per_thread, bool enabled)
    : num_warps_(num_warps)
    , regs_per_thread_(regs_per_thread)
    , enabled_(enabled)
    , ready_cycles_(static_cast<size_t>(num_warps) * regs_per_thread, 0ULL)
{
    if (num_warps == 0 || regs_per_thread == 0) {
        throw std::runtime_error("Scoreboard num_warps and regs_per_thread must be >= 1");
    }
}

void Scoreboard::check_indices(uint32_t warp_id, uint16_t reg) const {
    if (warp_id >= num_warps_) {
        throw std::runtime_error(
            "Scoreboard warp_id out of bounds: " + std::to_string(warp_id));
    }
    if (reg >= regs_per_thread_) {
        throw std::runtime_error(
            "Scoreboard register out of bounds: R" + std::to_string(reg));
    }
}

uint64_t Scoreboard::register_ready_cycle(uint32_t warp_id, uint16_t reg) const {
    check_indices(warp_id, reg);
    return ready_cycles_[static_cast<size_t>(warp_id) * regs_per_thread_ + reg];
}

bool Scoreboard::is_ready(uint32_t warp_id,
                          const Instruction& inst,
                          uint64_t current_cycle) const {
    if (!enabled_) {
        return true;
    }

    for (uint16_t r : inst.read_registers()) {
        if (register_ready_cycle(warp_id, r) > current_cycle) {
            return false;
        }
    }
    for (uint16_t w : inst.written_registers()) {
        if (register_ready_cycle(warp_id, w) > current_cycle) {
            return false;
        }
    }
    return true;
}

void Scoreboard::reserve(uint32_t warp_id,
                         const Instruction& inst,
                         uint64_t ready_cycle) {
    if (!enabled_) {
        return;
    }
    for (uint16_t w : inst.written_registers()) {
        check_indices(warp_id, w);
        const size_t idx = static_cast<size_t>(warp_id) * regs_per_thread_ + w;
        ready_cycles_[idx] = std::max(ready_cycles_[idx], ready_cycle);
    }
}

void Scoreboard::clear_warp(uint32_t warp_id) {
    if (warp_id >= num_warps_) {
        throw std::runtime_error(
            "Scoreboard::clear_warp warp_id out of bounds: " + std::to_string(warp_id));
    }
    const size_t begin = static_cast<size_t>(warp_id) * regs_per_thread_;
    std::fill(ready_cycles_.begin() + static_cast<ptrdiff_t>(begin),
              ready_cycles_.begin() + static_cast<ptrdiff_t>(begin + regs_per_thread_),
              0ULL);
}

void Scoreboard::reset() noexcept {
    std::fill(ready_cycles_.begin(), ready_cycles_.end(), 0ULL);
}

} // namespace jpgpu
