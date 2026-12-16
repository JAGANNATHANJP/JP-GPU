#pragma once
/// @file warp.hpp
/// @brief SIMT warp functional execution state (32-bit registers + SIMT stack).

#include "compute/instruction.hpp"
#include "memory/memory_space.hpp"

#include <cstdint>
#include <limits>
#include <vector>

namespace jpgpu {

/// 3D grid/block dimension or coordinate tuple.
struct Dim3 {
    uint32_t x = 1;
    uint32_t y = 1;
    uint32_t z = 1;
};

/// Single entry on the SIMT reconvergence stack.
struct SimtEntry {
    uint32_t reconverge_pc = std::numeric_limits<uint32_t>::max();
    uint32_t next_pc       = 0;
    uint64_t active_mask   = 0;
};

/// Functional state and SIMT execution unit for a single warp.
class Warp {
public:
    Warp(uint32_t warp_id,
         uint32_t warp_size,
         uint32_t regs_per_thread,
         Dim3 block_idx,
         Dim3 block_dim,
         Dim3 grid_dim,
         std::vector<Dim3> thread_coords,
         uint64_t initial_active_mask);

    [[nodiscard]] uint32_t warp_id() const noexcept { return warp_id_; }
    [[nodiscard]] uint32_t warp_size() const noexcept { return warp_size_; }
    [[nodiscard]] uint32_t regs_per_thread() const noexcept { return regs_per_thread_; }

    [[nodiscard]] bool finished() const noexcept { return stack_.empty(); }
    [[nodiscard]] bool at_barrier() const noexcept { return at_barrier_; }
    void release_barrier() noexcept { at_barrier_ = false; }

    [[nodiscard]] uint32_t current_pc() const;
    [[nodiscard]] uint64_t active_mask() const noexcept;
    [[nodiscard]] uint64_t instructions_executed() const noexcept { return instructions_executed_; }

    /// Execute one JP-ISA instruction for this warp functionally.
    void execute_step(const std::vector<Instruction>& program,
                      const std::vector<uint64_t>& kernel_params,
                      MemorySpace& global_mem,
                      MemorySpace& shared_mem);

    /// Direct register inspection helpers (for testing & debugging).
    [[nodiscard]] uint32_t read_u32(uint32_t lane, uint16_t reg) const;
    void write_u32(uint32_t lane, uint16_t reg, uint32_t val);

    [[nodiscard]] int32_t read_i32(uint32_t lane, uint16_t reg) const;
    void write_i32(uint32_t lane, uint16_t reg, int32_t val);

    [[nodiscard]] float read_f32(uint32_t lane, uint16_t reg) const;
    void write_f32(uint32_t lane, uint16_t reg, float val);

    [[nodiscard]] uint64_t read_u64(uint32_t lane, uint16_t even_reg) const;
    void write_u64(uint32_t lane, uint16_t even_reg, uint64_t val);

    [[nodiscard]] double read_f64(uint32_t lane, uint16_t even_reg) const;
    void write_f64(uint32_t lane, uint16_t even_reg, double val);

private:
    [[nodiscard]] uint32_t read_special_reg(uint32_t lane, SpecialReg sr) const;
    void pop_completed_frames() noexcept;

    uint32_t warp_id_ = 0;
    uint32_t warp_size_ = 32;
    uint32_t regs_per_thread_ = 64;

    Dim3 block_idx_;
    Dim3 block_dim_;
    Dim3 grid_dim_;
    std::vector<Dim3> thread_coords_;

    std::vector<uint32_t> regs_;  // size = warp_size_ * regs_per_thread_
    std::vector<SimtEntry> stack_;
    uint64_t exited_mask_ = 0;
    bool at_barrier_ = false;
    uint64_t instructions_executed_ = 0;
};

} // namespace jpgpu
