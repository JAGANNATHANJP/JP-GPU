/// @file functional_simulator.cpp
/// @brief Implementation of Level 1 functional GPU grid launcher.

#include "simulator/functional_simulator.hpp"
#include "compute/thread_block.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace jpgpu {

void validate_kernel_launch(const GPUConfig& config, const KernelLaunch& kernel) {
    const uint32_t total_blocks = kernel.grid_dim.x * kernel.grid_dim.y * kernel.grid_dim.z;
    if (total_blocks == 0) {
        throw std::runtime_error("KernelLaunch grid_dim must contain at least 1 block");
    }

    const uint32_t threads_per_block = kernel.block_dim.x * kernel.block_dim.y * kernel.block_dim.z;
    if (threads_per_block == 0) {
        throw std::runtime_error("KernelLaunch block_dim must contain at least 1 thread");
    }
    if (threads_per_block > config.compute.max_threads_per_thread_block) {
        throw std::runtime_error(
            "KernelLaunch threads_per_block (" + std::to_string(threads_per_block) +
            ") exceeds max_threads_per_thread_block (" +
            std::to_string(config.compute.max_threads_per_thread_block) + ")");
    }

    if (kernel.regs_per_thread < 2u ||
        kernel.regs_per_thread > config.register_file.max_registers_per_thread) {
        throw std::runtime_error(
            "KernelLaunch regs_per_thread (" + std::to_string(kernel.regs_per_thread) +
            ") outside [2, " + std::to_string(config.register_file.max_registers_per_thread) + "]");
    }

    const uint32_t warps_per_block =
        (threads_per_block + config.compute.warp_size - 1u) / config.compute.warp_size;
    if (warps_per_block > config.compute.max_warps_per_sm) {
        throw std::runtime_error(
            "KernelLaunch warps_per_block (" + std::to_string(warps_per_block) +
            ") exceeds max_warps_per_sm (" +
            std::to_string(config.compute.max_warps_per_sm) + ")");
    }

    const uint64_t regs_per_block =
        static_cast<uint64_t>(warps_per_block) * config.compute.warp_size * kernel.regs_per_thread;
    if (regs_per_block > config.register_file.registers_per_sm) {
        throw std::runtime_error(
            "KernelLaunch registers per block (" + std::to_string(regs_per_block) +
            ") exceeds registers_per_sm (" +
            std::to_string(config.register_file.registers_per_sm) + ")");
    }

    const uint64_t max_shared_bytes = static_cast<uint64_t>(config.shared_memory.size_kb) * 1024ULL;
    if (kernel.shared_mem_bytes > max_shared_bytes) {
        throw std::runtime_error(
            "KernelLaunch shared_mem_bytes (" + std::to_string(kernel.shared_mem_bytes) +
            ") exceeds shared_memory per SM (" + std::to_string(max_shared_bytes) + " bytes)");
    }

    if (kernel.program.empty()) {
        throw std::runtime_error("KernelLaunch program cannot be empty");
    }

    for (size_t i = 0; i < kernel.program.size(); ++i) {
        const auto& inst = kernel.program[i];
        inst.validate(kernel.regs_per_thread);
        if (inst.opcode == Opcode::BRA) {
            if (inst.target_pc >= kernel.program.size()) {
                throw std::runtime_error(
                    "BRA target_pc out of bounds at PC=" + std::to_string(i));
            }
            if (inst.reconverge_pc >= kernel.program.size()) {
                throw std::runtime_error(
                    "BRA reconverge_pc out of bounds at PC=" + std::to_string(i));
            }
        }
    }
}

FunctionalSimulator::FunctionalSimulator(const GPUArchitecture& arch)
    : config_(arch.config())
{
}

FunctionalStats FunctionalSimulator::run(const KernelLaunch& kernel,
                                         MemorySpace& global_mem,
                                         uint64_t max_steps_per_block) const {
    validate_kernel_launch(config_, kernel);

    FunctionalStats stats;
    stats.blocks_per_sm.assign(config_.compute.num_compute_units, 0);

    const uint32_t shared_kb = std::max<uint32_t>(1u, (kernel.shared_mem_bytes + 1023u) / 1024u);

    uint32_t linear_id = 0;
    for (uint32_t bz = 0; bz < kernel.grid_dim.z; ++bz) {
        for (uint32_t by = 0; by < kernel.grid_dim.y; ++by) {
            for (uint32_t bx = 0; bx < kernel.grid_dim.x; ++bx) {
                const uint32_t sm_id = linear_id % config_.compute.num_compute_units;
                stats.blocks_per_sm[sm_id] += 1;

                ThreadBlock block(linear_id,
                                  Dim3{bx, by, bz},
                                  kernel.block_dim,
                                  kernel.grid_dim,
                                  config_.compute.warp_size,
                                  kernel.regs_per_thread,
                                  shared_kb);

                block.execute_to_completion(
                    kernel.program, kernel.params, global_mem, max_steps_per_block);

                stats.total_blocks += 1;
                stats.total_warps += block.num_warps();
                stats.total_warp_instructions += block.total_warp_instructions();
                ++linear_id;
            }
        }
    }

    return stats;
}

} // namespace jpgpu
