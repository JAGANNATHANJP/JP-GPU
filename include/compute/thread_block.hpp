#pragma once
/// @file thread_block.hpp
/// @brief ThreadBlock functional state: warps, per-block shared memory, and BARRIER sync.

#include "compute/warp.hpp"
#include "memory/memory_space.hpp"

#include <cstdint>
#include <vector>

namespace jpgpu {

/// Functional representation of a CUDA-style thread block (CTA).
class ThreadBlock {
public:
    ThreadBlock(uint32_t block_linear_id,
                Dim3 block_idx,
                Dim3 block_dim,
                Dim3 grid_dim,
                uint32_t warp_size,
                uint32_t regs_per_thread,
                uint32_t shared_mem_kb);

    [[nodiscard]] uint32_t block_linear_id() const noexcept { return block_linear_id_; }
    [[nodiscard]] size_t num_warps() const noexcept { return warps_.size(); }
    [[nodiscard]] bool finished() const noexcept;
    [[nodiscard]] uint64_t total_warp_instructions() const noexcept;

    [[nodiscard]] std::vector<Warp>& warps() noexcept { return warps_; }
    [[nodiscard]] const std::vector<Warp>& warps() const noexcept { return warps_; }
    [[nodiscard]] MemorySpace& shared_mem() noexcept { return shared_mem_; }

    /// Release all waiting warps if every non-finished warp in the block has reached BARRIER.
    /// Returns true if a barrier release occurred.
    bool release_barriers_if_ready() noexcept;

    /// Functionally run all warps in this block to completion, enforcing BARRIER sync.
    void execute_to_completion(const std::vector<Instruction>& program,
                               const std::vector<uint64_t>& kernel_params,
                               MemorySpace& global_mem,
                               uint64_t max_steps = 1000000);

private:
    uint32_t block_linear_id_ = 0;
    MemorySpace shared_mem_;
    std::vector<Warp> warps_;
};

} // namespace jpgpu
