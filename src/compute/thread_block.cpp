/// @file thread_block.cpp
/// @brief Implementation of ThreadBlock functional execution and BARRIER synchronization.

#include "compute/thread_block.hpp"

#include <algorithm>
#include <stdexcept>

namespace jpgpu {

namespace {

uint64_t mask_for_active_lanes(uint32_t count) noexcept {
    if (count == 0) {
        return 0;
    }
    if (count >= 64u) {
        return ~0ULL;
    }
    return (1ULL << count) - 1ULL;
}

} // namespace

ThreadBlock::ThreadBlock(uint32_t block_linear_id,
                         Dim3 block_idx,
                         Dim3 block_dim,
                         Dim3 grid_dim,
                         uint32_t warp_size,
                         uint32_t regs_per_thread,
                         uint32_t shared_mem_kb)
    : block_linear_id_(block_linear_id)
    , shared_mem_(static_cast<uint64_t>(shared_mem_kb) * 1024ULL)
{
    const uint32_t total_threads = block_dim.x * block_dim.y * block_dim.z;
    if (total_threads == 0) {
        throw std::runtime_error("ThreadBlock must have at least 1 thread");
    }
    if (warp_size == 0 || warp_size > 64u) {
        throw std::runtime_error("ThreadBlock warp_size must be in [1, 64]");
    }

    const uint32_t num_warps = (total_threads + warp_size - 1u) / warp_size;
    warps_.reserve(num_warps);

    for (uint32_t w = 0; w < num_warps; ++w) {
        const uint32_t start_tid = w * warp_size;
        const uint32_t remaining = total_threads - start_tid;
        const uint32_t active_lanes = std::min(remaining, warp_size);

        std::vector<Dim3> coords(warp_size);
        for (uint32_t lane = 0; lane < active_lanes; ++lane) {
            const uint32_t linear_tid = start_tid + lane;
            const uint32_t tx = linear_tid % block_dim.x;
            const uint32_t ty = (linear_tid / block_dim.x) % block_dim.y;
            const uint32_t tz = linear_tid / (block_dim.x * block_dim.y);
            coords[lane] = Dim3{tx, ty, tz};
        }

        warps_.emplace_back(w,
                            warp_size,
                            regs_per_thread,
                            block_idx,
                            block_dim,
                            grid_dim,
                            std::move(coords),
                            mask_for_active_lanes(active_lanes));
    }
}

bool ThreadBlock::finished() const noexcept {
    return std::all_of(warps_.begin(), warps_.end(),
                       [](const Warp& w) { return w.finished(); });
}

uint64_t ThreadBlock::total_warp_instructions() const noexcept {
    uint64_t total = 0;
    for (const auto& w : warps_) {
        total += w.instructions_executed();
    }
    return total;
}

bool ThreadBlock::release_barriers_if_ready() noexcept {
    if (finished()) {
        return false;
    }
    const bool all_at_barrier_or_done = std::all_of(
        warps_.begin(), warps_.end(),
        [](const Warp& w) { return w.finished() || w.at_barrier(); });
    if (!all_at_barrier_or_done) {
        return false;
    }
    bool released = false;
    for (auto& w : warps_) {
        if (!w.finished() && w.at_barrier()) {
            w.release_barrier();
            released = true;
        }
    }
    return released;
}

void ThreadBlock::execute_to_completion(const std::vector<Instruction>& program,
                                        const std::vector<uint64_t>& kernel_params,
                                        MemorySpace& global_mem,
                                        uint64_t max_steps) {
    uint64_t steps = 0;
    while (!finished()) {
        bool progressed = false;
        for (auto& w : warps_) {
            if (!w.finished() && !w.at_barrier()) {
                w.execute_step(program, kernel_params, global_mem, shared_mem_);
                progressed = true;
                ++steps;
                if (steps > max_steps) {
                    throw std::runtime_error(
                        "ThreadBlock exceeded max_steps (" + std::to_string(max_steps) + ")");
                }
            }
        }

        // Release BARRIER once every non-finished warp has reached it.
        if (release_barriers_if_ready()) {
            progressed = true;
        }

        if (!progressed && !finished()) {
            throw std::runtime_error("ThreadBlock deadlocked before completion");
        }
    }
}

} // namespace jpgpu
