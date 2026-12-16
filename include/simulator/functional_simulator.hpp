#pragma once
/// @file functional_simulator.hpp
/// @brief Level 1 functional GPU kernel launcher and grid execution engine.

#include "architecture/gpu_architecture.hpp"
#include "compute/instruction.hpp"
#include "compute/warp.hpp"
#include "memory/memory_space.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace jpgpu {

/// Launch descriptor for a JP-ISA kernel execution.
struct KernelLaunch {
    std::string              name             = "unnamed_kernel";
    Dim3                     grid_dim         {1, 1, 1};
    Dim3                     block_dim        {32, 1, 1};
    uint32_t                 regs_per_thread  = 32;
    uint32_t                 shared_mem_bytes = 0;
    std::vector<Instruction> program;
    std::vector<uint64_t>    params;
};

/// Summary metrics reported by Level 1 functional execution (no timing/cycles).
struct FunctionalStats {
    uint64_t              total_blocks            = 0;
    uint64_t              total_warps             = 0;
    uint64_t              total_warp_instructions = 0;
    std::vector<uint64_t> blocks_per_sm;
};

/// Validate kernel launch dimensions, SM resource limits, and JP-ISA instructions.
/// Throws std::runtime_error on the first violation.
void validate_kernel_launch(const GPUConfig& config, const KernelLaunch& kernel);

/// Level 1 functional GPU simulator: validates launch constraints and executes
/// every thread block to completion for output-correctness verification.
class FunctionalSimulator {
public:
    explicit FunctionalSimulator(const GPUArchitecture& arch);

    [[nodiscard]] FunctionalStats run(const KernelLaunch& kernel,
                                      MemorySpace& global_mem,
                                      uint64_t max_steps_per_block = 1000000) const;

private:
    GPUConfig config_;
};

} // namespace jpgpu
